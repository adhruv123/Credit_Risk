(() => {
  const API_URL = "https://credit-risk-344m.onrender.com";
  const form = document.getElementById("riskForm");
  const submitBtn = document.getElementById("submitBtn");
  const errorNote = document.getElementById("errorNote");
  const verdict = document.getElementById("verdict");

  const incomeInput = document.getElementById("person_income");
  const amountInput = document.getElementById("loan_amnt");
  const percentInput = document.getElementById("loan_percent_income");

  const gaugeFill = document.getElementById("gaugeFill");
  const gaugeThreshold = document.getElementById("gaugeThreshold");
  const probNumber = document.getElementById("probNumber");
  const stampBadge = document.getElementById("stampBadge");
  const stampText = document.getElementById("stampText");

  const factProb = document.getElementById("factProb");
  const factThreshold = document.getElementById("factThreshold");
  const factResult = document.getElementById("factResult");

  const apiDot = document.getElementById("apiDot");
  const apiStatusText = document.getElementById("apiStatusText");

  const GAUGE_CIRCUMFERENCE = 540.35; // 2 * PI * 86, matches CSS

  const NUMBER_FIELDS = [
    "person_age", "person_income", "person_emp_length",
    "loan_amnt", "loan_int_rate", "cb_person_cred_hist_length",
  ];
  const SELECT_FIELDS = [
    "person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file",
  ];
  const FIELDS = [...NUMBER_FIELDS, ...SELECT_FIELDS];
  const byId = (id) => document.getElementById(id);

  const LABELS = {
    person_age: "Age",
    person_income: "Annual income",
    person_home_ownership: "Home ownership",
    person_emp_length: "Employment length",
    loan_intent: "Loan purpose",
    loan_grade: "Loan grade",
    loan_amnt: "Loan amount",
    loan_int_rate: "Interest rate",
    loan_percent_income: "Loan-to-income ratio",
    cb_person_default_on_file: "Prior default",
    cb_person_cred_hist_length: "Credit history length",
  };

  // ---------- Loan-to-income ratio (display only, the API derives its own) ----------
  function recalcPercent() {
    const ratio = parseFloat(amountInput.value) / parseFloat(incomeInput.value);
    percentInput.textContent = Number.isFinite(ratio) && ratio >= 0 ? ratio.toFixed(2) : "—";
  }
  incomeInput.addEventListener("input", recalcPercent);
  amountInput.addEventListener("input", recalcPercent);
  recalcPercent();

  // ---------- Validation ----------
  // Limits come from the min / max / step attributes in index.html.
  function getError(id) {
    const el = byId(id);
    if (el.tagName === "SELECT") return el.value ? "" : "Please choose an option.";
    if (el.validity.badInput) return "Enter a number.";
    if (el.value.trim() === "") return "This field is required.";

    const value = Number(el.value);
    const min = Number(el.min);
    const max = Number(el.max);
    if (value < min || value > max) {
      return `Enter a value from ${min.toLocaleString("en-US")} to ${max.toLocaleString("en-US")}.`;
    }
    if (el.validity.stepMismatch) {
      if (el.step === "1") return "Enter a whole number.";
      return el.step === "0.5" ? "Use steps of half a year." : "Use at most two decimals.";
    }

    const age = Number(byId("person_age").value);
    if (age >= 18) {
      if (id === "person_emp_length" && value > age - 14) {
        return `Too long for age ${age}: the maximum is ${age - 14} years.`;
      }
      if (id === "cb_person_cred_hist_length" && value > age - 16) {
        return `Too long for age ${age}: the maximum is ${age - 16} years.`;
      }
    }
    return "";
  }

  function validateField(id) {
    const message = getError(id);
    const note = byId(`${id}_error`);
    note.textContent = message;
    note.hidden = !message;
    byId(id).setAttribute("aria-invalid", String(Boolean(message)));
    return !message;
  }

  FIELDS.forEach((id) => {
    byId(id).addEventListener("change", () => {
      validateField(id);
      if (id === "person_age") {
        validateField("person_emp_length");
        validateField("cb_person_cred_hist_length");
      }
    });
    // Once a field is marked wrong, clear the message as soon as it is fixed
    byId(id).addEventListener("input", () => {
      if (byId(id).getAttribute("aria-invalid") === "true") validateField(id);
    });
  });

  // ---------- Typical interest rate for the chosen grade ----------
  let gradeRates = {};
  function updateRateHint() {
    const range = gradeRates[byId("loan_grade").value];
    const typical = range ? ` Grade ${byId("loan_grade").value} is usually ${range[0]} to ${range[1]}%.` : "";
    byId("loan_int_rate_hint").textContent = `Yearly rate in percent, 1 to 40.${typical}`;
  }
  byId("loan_grade").addEventListener("change", updateRateHint);
  fetch("/model-info")
    .then((res) => (res.ok ? res.json() : Promise.reject(new Error("no model info"))))
    .then((info) => { gradeRates = info.grade_rate_ranges; updateRateHint(); })
    .catch(() => {}); // the hint is optional

  // ---------- Example applicants ----------
  const SAMPLES = {
    low: {
      person_age: 35, person_income: 85000, person_home_ownership: "MORTGAGE", person_emp_length: 8,
      loan_intent: "EDUCATION", loan_grade: "A", loan_amnt: 8000, loan_int_rate: 7.5,
      cb_person_default_on_file: "N", cb_person_cred_hist_length: 10,
    },
    high: {
      person_age: 24, person_income: 30000, person_home_ownership: "RENT", person_emp_length: 1,
      loan_intent: "MEDICAL", loan_grade: "D", loan_amnt: 12000, loan_int_rate: 15.5,
      cb_person_default_on_file: "Y", cb_person_cred_hist_length: 3,
    },
  };
  document.querySelectorAll("[data-sample]").forEach((button) => {
    button.addEventListener("click", () => {
      Object.entries(SAMPLES[button.dataset.sample]).forEach(([id, value]) => { byId(id).value = value; });
      FIELDS.forEach(validateField);
      recalcPercent();
      updateRateHint();
      clearError();
    });
  });

  // ---------- Service status check ----------
  fetch("/health")
    .then((res) => {
      if (res.ok) {
        apiDot.classList.add("ok");
        apiStatusText.textContent = "service ready";
      } else {
        throw new Error("bad status");
      }
    })
    .catch(() => {
      apiDot.classList.add("down");
      apiStatusText.textContent = "service unreachable";
    });

  // ---------- Helpers ----------
  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitBtn.classList.toggle("loading", isLoading);
    submitBtn.querySelector(".btn-label").textContent = isLoading
      ? "Reviewing file…"
      : "Assess risk";
  }

  function showError(message) {
    errorNote.textContent = message;
    errorNote.hidden = false;
  }

  function clearError() {
    errorNote.hidden = true;
    errorNote.textContent = "";
  }

  function animateNumber(el, from, to, duration) {
    const start = performance.now();
    function tick(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const value = from + (to - from) * eased;
      el.textContent = value.toFixed(1);
      if (t < 1) requestAnimationFrame(tick);
      else el.textContent = to.toFixed(1);
    }
    requestAnimationFrame(tick);
  }

  function renderVerdict(data) {
    const probabilityPct = data.default_probability * 100;
    const thresholdPct = data.threshold * 100;
    const isHighRisk = data.default_prediction === 1;

    verdict.hidden = false;
    verdict.scrollIntoView({ behavior: "smooth", block: "nearest" });

    // Gauge fill
    const offset = GAUGE_CIRCUMFERENCE * (1 - probabilityPct / 100);
    gaugeFill.style.stroke = isHighRisk ? "var(--risk-red)" : "var(--brass)";
    requestAnimationFrame(() => {
      gaugeFill.style.strokeDashoffset = offset;
    });

    // Threshold tick
    gaugeThreshold.style.transform = `rotate(${thresholdPct * 3.6}deg)`;

    // Number readout
    animateNumber(probNumber, 0, probabilityPct, 1000);

    // Stamp
    stampBadge.classList.remove("stamp--in", "risk-high");
    void stampBadge.offsetWidth; // restart animation
    if (isHighRisk) {
      stampBadge.classList.add("risk-high");
      stampText.textContent = "HIGH RISK";
    } else {
      stampText.textContent = "LOW RISK";
    }
    requestAnimationFrame(() => stampBadge.classList.add("stamp--in"));

    // Ledger facts
    factProb.textContent = `${probabilityPct.toFixed(1)}%`;
    factThreshold.textContent = `${thresholdPct.toFixed(1)}%`;
    factResult.textContent = data.result;

    renderReasons(data.contributions);
    renderNotes(data.warnings);
  }

  function displayValue(field, value) {
    const el = byId(field);
    if (el && el.tagName === "SELECT") {
      const option = [...el.options].find((o) => o.value === value);
      return option ? option.textContent.split(" — ")[0] : value;
    }
    if (field === "person_income" || field === "loan_amnt") return `$${Number(value).toLocaleString("en-US")}`;
    if (field === "loan_int_rate") return `${value}%`;
    return String(value);
  }

  function renderReasons(contributions) {
    const top = contributions.slice(0, 6);
    const largest = Math.max(...top.map((c) => Math.abs(c.impact)), 0.0001);
    byId("reasonList").replaceChildren(...top.map((c) => {
      const raises = c.impact > 0;
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.className = "reason__name";
      name.textContent = `${LABELS[c.feature]}: ${displayValue(c.feature, c.value)}`;
      const track = document.createElement("span");
      track.className = "reason__track";
      const bar = document.createElement("span");
      bar.className = `reason__bar ${raises ? "up" : "down"}`;
      bar.style.width = `${(Math.abs(c.impact) / largest) * 100}%`;
      track.append(bar);
      const effect = document.createElement("span");
      effect.className = "reason__effect";
      effect.textContent = `${raises ? "+" : "−"}${Math.abs(c.impact).toFixed(2)}`;
      effect.setAttribute("aria-label", `${raises ? "raises" : "lowers"} risk by ${Math.abs(c.impact).toFixed(2)}`);
      item.append(name, track, effect);
      return item;
    }));
  }

  function renderNotes(warnings) {
    const list = byId("noteList");
    list.hidden = warnings.length === 0;
    list.replaceChildren(...warnings.map((text) => {
      const item = document.createElement("li");
      item.textContent = text;
      return item;
    }));
  }

  // ---------- Submit ----------
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();

    const invalid = [...form.elements].filter((el) => FIELDS.includes(el.id) && !validateField(el.id));
    if (invalid.length) {
      showError(`Please fix ${invalid.length === 1 ? "1 field" : `${invalid.length} fields`} marked in red.`);
      invalid[0].focus();
      return;
    }

    setLoading(true);
    const payload = {};
    NUMBER_FIELDS.forEach((id) => { payload[id] = Number(byId(id).value); });
    SELECT_FIELDS.forEach((id) => { payload[id] = byId(id).value; });

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const body = await res.json().catch(() => null);
        const detail = Array.isArray(body?.detail)
          ? body.detail.map((d) => d.msg.replace("Value error, ", "")).join(" ")
          : `The service returned an error (HTTP ${res.status}).`;
        throw new Error(detail);
      }

      const data = await res.json();
      renderVerdict(data);
    } catch (err) {
      // fetch() rejects with a TypeError when the network request itself fails
      showError(err instanceof TypeError ? "Could not reach the service. Please try again." : err.message);
    } finally {
      setLoading(false);
    }
  });
})();

"""Request and response models. These limits are the authoritative validation;
the HTML form repeats them so users get feedback before submitting."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

MIN_WORKING_AGE = 14
MIN_CREDIT_AGE = 16


class LoanApplication(BaseModel):
    model_config = ConfigDict(
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "person_age": 30,
                "person_income": 55000,
                "person_home_ownership": "RENT",
                "person_emp_length": 5,
                "loan_intent": "PERSONAL",
                "loan_grade": "B",
                "loan_amnt": 10000,
                "loan_int_rate": 11.0,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 6,
            }
        },
    )

    person_age: int = Field(ge=18, le=100, description="Applicant age in years")
    person_income: float = Field(ge=1000, le=10_000_000, description="Annual income in USD")
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"]
    person_emp_length: float = Field(ge=0, le=60, description="Years in employment")
    loan_intent: Literal["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(ge=500, le=35_000, description="Loan amount in USD")
    loan_int_rate: float = Field(ge=1, le=40, description="Annual interest rate in percent")
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(ge=0, le=60, description="Credit history in years")

    @computed_field
    @property
    def loan_percent_income(self) -> float:
        """Derived here so it can never disagree with income and loan amount."""
        return round(self.loan_amnt / self.person_income, 2)

    @model_validator(mode="after")
    def check_against_age(self):
        if self.person_emp_length > self.person_age - MIN_WORKING_AGE:
            raise ValueError(
                f"Employment length is too long for age {self.person_age}: "
                f"the maximum is {self.person_age - MIN_WORKING_AGE} years."
            )
        if self.cb_person_cred_hist_length > self.person_age - MIN_CREDIT_AGE:
            raise ValueError(
                f"Credit history is too long for age {self.person_age}: "
                f"the maximum is {self.person_age - MIN_CREDIT_AGE} years."
            )
        return self


class Contribution(BaseModel):
    feature: str
    value: str | float
    impact: float = Field(description="SHAP value in log-odds; positive raises the risk")


class Prediction(BaseModel):
    default_probability: float
    default_prediction: int
    threshold: float
    result: Literal["High Risk", "Low Risk"]
    contributions: list[Contribution]
    warnings: list[str]

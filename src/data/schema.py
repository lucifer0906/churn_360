from typing import Literal, get_args

from pydantic import BaseModel, Field, model_validator

BinaryYesNoType = Literal["Yes", "No"]
GenderType = Literal["Female", "Male"]
InternetServiceType = Literal["DSL", "Fiber optic", "No"]
ContractType = Literal["Month-to-month", "One year", "Two year"]
PaymentMethodType = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


class CustomerFeatures(BaseModel):
    gender: GenderType
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: BinaryYesNoType
    Dependents: BinaryYesNoType
    tenure: int = Field(ge=0, le=72)
    PhoneService: BinaryYesNoType
    MultipleLines: Literal["No phone service", "No", "Yes"]
    InternetService: InternetServiceType
    OnlineSecurity: Literal["No internet service", "No", "Yes"]
    OnlineBackup: Literal["No internet service", "No", "Yes"]
    DeviceProtection: Literal["No internet service", "No", "Yes"]
    TechSupport: Literal["No internet service", "No", "Yes"]
    StreamingTV: Literal["No internet service", "No", "Yes"]
    StreamingMovies: Literal["No internet service", "No", "Yes"]
    Contract: ContractType
    PaperlessBilling: BinaryYesNoType
    PaymentMethod: PaymentMethodType
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)

    model_config = {
        "extra": "forbid",
        "allow_inf_nan": False,
        "str_strip_whitespace": True,
        "json_schema_extra": {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.35,
                "TotalCharges": 845.5,
            }
        },
    }

    @model_validator(mode="after")
    def consistent_services(self):
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("Multiple lines must match phone service")
        for name in INTERNET_ADDONS:
            if (self.InternetService == "No") != (getattr(self, name) == "No internet service"):
                raise ValueError(f"{name} must match internet service")
        return self


INTERNET_ADDONS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)
FEATURE_COLUMNS = list(CustomerFeatures.model_fields)
ALLOWED_VALUES = {
    k: set(get_args(v.annotation))
    for k, v in CustomerFeatures.model_fields.items()
    if k not in {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}
}
EXAMPLE = CustomerFeatures.model_config["json_schema_extra"]["example"]

"""BentoML servis za predikciju otkazivanja hotelskih rezervacija.

Pokretanje (iz ovog foldera):

    bentoml serve service:HotelBookingService

(Fleg --reload omogucava automatski restart servisa pri izmeni koda,
ali na Windows-u ima poznate probleme sa procesnim supervizorom
"circus" koji koristi -- servis se tad prijavi kao pokrenut, ali port
ostaje nedostupan. Ako je potreban auto-reload tokom razvoja, koristiti
Linux/macOS ili WSL.)

Servis ucitava model sacuvan u BentoML lokalnom skladistu pod
tagom "hotel_booking_model:latest" (videti production.ipynb) i
izlaze ga preko REST API-ja na /predict.
"""

import bentoml
import pandas as pd
from bentoml.models import BentoModel
from pydantic import BaseModel, Field


class BookingRequest(BaseModel):
    no_of_adults: int = Field(ge=0)
    no_of_weekend_nights: str
    no_of_week_nights: str
    type_of_meal_plan: str
    room_type_reserved: str
    lead_time: int = Field(ge=0)
    arrival_year: int
    arrival_month: int = Field(ge=1, le=12)
    arrival_date: int = Field(ge=1, le=31)
    market_segment_type: str
    avg_price_per_room: float = Field(ge=0)
    with_children: int = Field(ge=0, le=1)
    has_special_requests: int = Field(ge=0, le=1)


class BookingResponse(BaseModel):
    booking_status: str
    cancellation_probability: float


@bentoml.service(
    name="hotel_booking_service",
    resources={"cpu": "1"},
)
class HotelBookingService:
    model_ref = BentoModel("hotel_booking_model:latest")

    def __init__(self):
        self.model = bentoml.sklearn.load_model(self.model_ref)

    @bentoml.api
    def predict(self, request: BookingRequest) -> BookingResponse:
        X = pd.DataFrame([request.model_dump()])

        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0, 1]

        return BookingResponse(
            booking_status="Canceled" if prediction == 1 else "Not Canceled",
            cancellation_probability=round(float(probability), 4),
        )

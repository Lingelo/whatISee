import csv
import io

import httpx

from app.config import settings
from app.models.schemas import FIRMSHotspot, FireWatchResult


class FIRMSService:
    """Client for NASA FIRMS (Fire Information for Resource Management System) API."""

    def __init__(self):
        self.base_url = settings.firms_base_url
        self.api_key = settings.firms_api_key

    async def get_hotspots(
        self,
        lat: float,
        lon: float,
        radius_km: float = 100,
        days: int = 1,
        source: str = "VIIRS_SNPP_NRT",
    ) -> FireWatchResult:
        if not self.api_key:
            raise ValueError(
                "NASA FIRMS API key not configured. "
                "Get one free at https://firms.modaps.eosdis.nasa.gov/api/area/"
            )

        # FIRMS area endpoint: /api/area/csv/{key}/{source}/{coords}/{days}
        # coords format: lat,lon,radius_km
        url = (
            f"{self.base_url}/area/csv/{self.api_key}/{source}"
            f"/{lat},{lon},{radius_km}/{days}"
        )

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(url)
            response.raise_for_status()

        hotspots = []
        reader = csv.DictReader(io.StringIO(response.text))
        for row in reader:
            hotspots.append(
                FIRMSHotspot(
                    latitude=float(row.get("latitude", 0)),
                    longitude=float(row.get("longitude", 0)),
                    brightness=float(row.get("bright_ti4", row.get("brightness", 0))),
                    confidence=row.get("confidence", "unknown"),
                    acq_date=row.get("acq_date", ""),
                    acq_time=row.get("acq_time", ""),
                    satellite=row.get("satellite", source),
                )
            )

        return FireWatchResult(
            hotspots=hotspots,
            total=len(hotspots),
            source=source,
        )


firms_service = FIRMSService()

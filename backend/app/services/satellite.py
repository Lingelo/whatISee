import io
import math

import httpx
from PIL import Image


ESRI_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services"
    "/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)


def lat_lon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """Convert lat/lon to tile x, y at given zoom level."""
    n = 2**zoom
    x = int((lon + 180) / 360 * n)
    lat_rad = math.radians(lat)
    y = int((1 - math.log(math.tan(lat_rad) + 1 / math.cos(lat_rad)) / math.pi) / 2 * n)
    return x, y


async def capture_satellite_area(
    lat: float,
    lon: float,
    zoom: int = 15,
    grid_size: int = 3,
) -> Image.Image:
    """Capture a grid of satellite tiles centered on lat/lon.

    grid_size=3 means 3x3 tiles = 768x768px at 256px per tile.
    """
    center_x, center_y = lat_lon_to_tile(lat, lon, zoom)
    offset = grid_size // 2

    tile_size = 256
    result = Image.new("RGB", (grid_size * tile_size, grid_size * tile_size))

    async with httpx.AsyncClient(timeout=15) as client:
        for dy in range(grid_size):
            for dx in range(grid_size):
                tx = center_x - offset + dx
                ty = center_y - offset + dy
                url = ESRI_TILE_URL.format(z=zoom, x=tx, y=ty)
                resp = await client.get(url)
                if resp.status_code == 200:
                    tile = Image.open(io.BytesIO(resp.content))
                    result.paste(tile, (dx * tile_size, dy * tile_size))

    return result


def tile_bounds(x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
    """Return (south, west, north, east) for a tile."""
    n = 2**zoom

    def tile_lat(ty: int) -> float:
        lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ty / n)))
        return math.degrees(lat_rad)

    west = x / n * 360 - 180
    east = (x + 1) / n * 360 - 180
    north = tile_lat(y)
    south = tile_lat(y + 1)
    return south, west, north, east


def get_capture_bounds(
    lat: float, lon: float, zoom: int, grid_size: int = 3
) -> tuple[float, float, float, float]:
    """Return (south, west, north, east) of the captured area."""
    center_x, center_y = lat_lon_to_tile(lat, lon, zoom)
    offset = grid_size // 2
    top_left = tile_bounds(center_x - offset, center_y - offset, zoom)
    bottom_right = tile_bounds(center_x + offset, center_y + offset, zoom)
    return bottom_right[0], top_left[1], top_left[2], bottom_right[3]

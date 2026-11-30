"""References shared by the two experimental search pages."""

from dataclasses import dataclass
from hashlib import sha256

from utils.data_loader import decode_image


@dataclass(frozen=True)
class Reference:
    image_id: str = ""
    payload: bytes | None = None

    @classmethod
    def from_upload(cls, data, category, payload):
        digest = sha256(payload).hexdigest()
        match = next(
            (image_id for image_id in data.ids(category, "full")
             if data.files[image_id]["sha256"] == digest),
            "",
        )
        return cls(match, payload)

    @property
    def cache_key(self):
        if self.image_id:
            return ("gallery", self.image_id)
        return ("upload", sha256(self.payload).hexdigest())

    def image(self, data):
        return decode_image(self.payload) if self.payload is not None else data.image(self.image_id)

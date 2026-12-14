from __future__ import annotations

import numpy as np

from api import BaseInput
from nodes.impl.comicread import return_image
from nodes.impl.native_png import NativePng
from nodes.properties.inputs import ImageInput, TextInput

from .. import io_group


class ReturnImageInput(BaseInput[np.ndarray | NativePng]):
    def __init__(self):
        self.pixels = ImageInput(channels=[1, 3, 4])
        super().__init__(
            self.pixels.input_type,
            self.pixels.label,
            associated_type=np.ndarray | NativePng,
        )

    def enforce(self, value: object) -> np.ndarray | NativePng:
        if isinstance(value, NativePng):
            return value
        pixels = self.pixels.enforce(value)
        assert isinstance(pixels, np.ndarray)
        return pixels

    def get_error_value(self, value: object):
        return self.pixels.get_error_value(value)


@io_group.register(
    schema_id="chainner:image:return_image",
    name="Return Image",
    description="Returns a processed PNG to the ComicReadScript request. Connect Request ID directly from Receive Image. A processing error stops the service; fix the workflow and run again.",
    icon="BsImages",
    inputs=[ReturnImageInput(), TextInput("Request ID")],
    outputs=[],
    side_effects=True,
)
def return_image_node(image: np.ndarray | NativePng, request_id: str) -> None:
    return_image(image, request_id)

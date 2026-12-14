from __future__ import annotations

import numpy as np

from nodes.properties.inputs import ImageInput, SliderInput
from nodes.properties.outputs import BoolOutput

from .. import miscellaneous_group


@miscellaneous_group.register(
    schema_id="chainner:image:is_grayscale",
    name="Is Grayscale",
    description="Checks if the input image is grayscale by checking if all color channels are identical within a given tolerance.",
    icon="BsSquareHalf",
    inputs=[
        ImageInput().with_docs("Input image to check for grayscale."),
        SliderInput(
            "Tolerance", default=0, min=0, max=255, precision=0, step=1
        ).with_docs("Tolerance for channel differences."),
    ],
    outputs=[
        BoolOutput("Is Grayscale").with_docs(
            "True if the image is grayscale within the specified tolerance, False otherwise."
        ),
    ],
)
def is_grayscale_node(img: np.ndarray, tolerance: int = 0) -> bool:
    if img.ndim == 2 or img.shape[2] == 1:
        return True

    # The epsilon absorbs float32 rounding, e.g. |128/255 - 127/255| is slightly
    # more than 1/255 in float32.
    threshold = tolerance / 255.0 + 1e-6

    # Bound the working set and stop at the first color strip. Keep the
    # original comparison against channel zero, including near the threshold.
    rows = max(1, 131072 // max(1, img.shape[1]))
    for y in range(0, img.shape[0], rows):
        strip = img[y : y + rows]
        for channel in (1, 2):
            diff = strip[:, :, 0] - strip[:, :, channel]
            if not np.all(np.abs(diff, out=diff) <= threshold):
                return False
    return True

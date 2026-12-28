import tempfile
import unittest
from pathlib import Path

import numpy
import PIL.Image

from scopyon import Image


class TestImageSavefig(unittest.TestCase):

    def save_and_read(self, filename, pixels, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / filename
            Image.savefig(path, pixels, **kwargs)
            with PIL.Image.open(path) as saved:
                return numpy.array(saved)

    def test_integer_png_clips_to_16_bits(self):
        pixels = numpy.array([[-1, 0, 256, 65535, 65536]], dtype=numpy.int32)
        expected = numpy.array([[0, 0, 256, 65535, 65535]], dtype=numpy.uint16)
        for suffix in ('.png', '.PNG', '.apng'):
            with self.subTest(suffix=suffix):
                saved = self.save_and_read('image' + suffix, pixels)
                numpy.testing.assert_array_equal(saved, expected, strict=True)

    def test_integer_png_to_named_file(self):
        pixels = numpy.array([[512]], dtype=numpy.int32)
        with tempfile.NamedTemporaryFile(suffix='.png') as target:
            Image.savefig(target, pixels)
            target.seek(0)
            with PIL.Image.open(target) as saved:
                numpy.testing.assert_array_equal(numpy.array(saved), pixels)

    def test_integer_tiff_preserves_signed_values(self):
        pixels = numpy.array([[-1, 0, 65536]], dtype=numpy.int32)
        saved = self.save_and_read('image.tiff', pixels)
        numpy.testing.assert_array_equal(saved, pixels, strict=True)

    def test_annotated_integer_png_preserves_color(self):
        pixels = numpy.full((5, 5), 42, dtype=numpy.int32)
        shape = dict(x=2, y=2, sigma=1, color='red')
        saved = self.save_and_read('image.png', pixels, shapes=[shape])
        numpy.testing.assert_array_equal(saved[1, 1], [255, 0, 0])
        numpy.testing.assert_array_equal(saved[2, 2], [42, 42, 42])

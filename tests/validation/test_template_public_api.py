import unittest

from syndoku.validation import (
    TemplateValidation,
    clear_template_validation_caches,
)


class TestTemplateConstraintPublicAPI(unittest.TestCase):
    def test_template_validation_is_exported_from_template_package(self):
        validation = TemplateValidation()

        self.assertEqual(validation.name, "TemplateValidation")
        self.assertTrue(callable(clear_template_validation_caches))


if __name__ == "__main__":
    unittest.main()

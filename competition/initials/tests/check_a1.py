import sys
import unittest

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromName("competition.initials.tests.test_letters")
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    total = 40 if result.wasSuccessful() else 0
    print(f"A1 {'PASS' if result.wasSuccessful() else 'FAIL'}: {total} of 40")
    sys.exit(0 if result.wasSuccessful() else 1)

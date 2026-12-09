import json,unittest,copy
from pathlib import Path
from pixel2.training.run_prepared import validate_config
class ConfigContractTests(unittest.TestCase):
    def test_production_is_locked(self):
        path=Path(__file__).resolve().parents[2]/"configs/pixel2/training/balanced-prepared.json"
        c=json.loads(path.read_text());self.assertEqual(validate_config(c),c)
        for changes in ({"mode":"production"},{"production_authorized":True},{"max_updates":101},{"parent_sha256":"wrong"},{"world_size":1}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                validate_config(dict(c,**changes))
if __name__=="__main__":unittest.main()

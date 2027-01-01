import os
import re
import sys
import unittest

from packaging.version import Version

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from jetson_containers.packages import find_package, find_packages, scan_packages

PKG_DIR = os.path.join(REPO, 'packages', 'attention', 'mergekv')

# mergekv monkey-patches the *SdpaAttention classes that the transformers 4.48
# attention refactor removed, so the pin in the install scripts has to stay
# below that or the patched forwards silently stop being the ones that run
ATTENTION_REFACTOR = Version('4.48')


def pinned_transformers(script):
    with open(os.path.join(PKG_DIR, script)) as file:
        return re.findall(r'transformers==([0-9][0-9.]*)', file.read())


class TestMergekvConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scan_packages()
        cls.pkgs = find_packages(['mergekv*'])
        cls.pkg = next(iter(cls.pkgs.values()))

    def test_discovered_by_package_loader(self):
        self.assertTrue(
            self.pkgs, 'no mergekv packages were discovered under packages/attention/'
        )
        self.assertEqual(self.pkg['group'], 'attention')
        self.assertEqual(self.pkg['path'], PKG_DIR)

    def test_default_and_builder_variants(self):
        names = set(self.pkgs)
        self.assertIn('mergekv:main', names)
        self.assertIn('mergekv:main-builder', names)
        for pkg in self.pkgs.values():
            self.assertEqual(pkg['build_args'].get('MERGEKV_VERSION'), 'main')
        self.assertEqual(
            self.pkgs['mergekv:main-builder']['build_args']['FORCE_BUILD'], 'on'
        )

    def test_dependencies_resolve(self):
        for dependency in self.pkg['depends']:
            self.assertIsNotNone(
                find_package(dependency, required=False),
                f"mergekv depends on '{dependency}' but the package loader can't resolve it",
            )
        self.assertIn('transformers', self.pkg['depends'])

    def test_transformers_pin_predates_attention_refactor(self):
        for script in ('install.sh', 'build.sh'):
            pins = pinned_transformers(script)
            self.assertTrue(pins, f'{script} no longer pins a transformers version')
            for pin in pins:
                self.assertLess(
                    Version(pin),
                    ATTENTION_REFACTOR,
                    f"{script} pins transformers {pin}, but the *SdpaAttention classes mergekv "
                    f"patches were removed in {ATTENTION_REFACTOR}",
                )

    def test_dockerfile_chains_onto_base_image(self):
        with open(os.path.join(PKG_DIR, 'Dockerfile')) as file:
            body = file.read()

        instructions = [
            x for x in body.splitlines() if x.strip() and not x.strip().startswith('#')
        ]
        self.assertEqual(instructions[0], 'ARG BASE_IMAGE')
        self.assertEqual(instructions[1], 'FROM ${BASE_IMAGE}')
        self.assertIn('ENV PYTHONPATH="/opt/mergekv:', body)

    def test_build_test_runs_on_gpu(self):
        self.assertEqual(self.pkg['buildkit_device'], 'nvidia.com/gpu=all')
        self.assertIn('test.py', self.pkg['test'])


if __name__ == '__main__':
    unittest.main()

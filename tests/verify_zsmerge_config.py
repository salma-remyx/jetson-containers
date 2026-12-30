"""Verifies the zsmerge package is picked up by the real package scanner.

Run directly, like the other package config tests:

    python3 tests/verify_zsmerge_config.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jetson_containers import L4T_VERSION
from jetson_containers.packages import (
    check_requirements,
    find_packages,
    group_packages,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCKERFILE = os.path.join(REPO_ROOT, 'packages', 'attention', 'zsmerge', 'Dockerfile')

VERSION = '0.1.0'


class TestZSMergeConfig(unittest.TestCase):

    def setUp(self):
        # the alias `zsmerge` only gets set on CUDA >= 12.6, so query the
        # versioned name directly and resolve the alias separately
        self.pkg = find_packages(f'zsmerge:{VERSION}')[f'zsmerge:{VERSION}']

    def test_discovered_by_alias(self):
        found = find_packages('zsmerge')
        self.assertEqual(list(found.keys()), [f'zsmerge:{VERSION}'])

    def test_metadata(self):
        self.assertEqual(self.pkg['group'], 'attention')
        self.assertEqual(self.pkg['depends'], ['pytorch', 'transformers'])
        self.assertEqual(self.pkg['dockerfile'], 'Dockerfile')
        self.assertEqual(self.pkg['test'], ['test.py'])
        self.assertEqual(self.pkg['build_args'], {'ZSMERGE_VERSION': VERSION})
        self.assertEqual(self.pkg['requires'], ['>=35'])
        self.assertTrue(check_requirements(self.pkg), L4T_VERSION)

    def test_builder_variant_forces_source_build(self):
        name = f'zsmerge:{VERSION}-builder'
        builder = find_packages(name)[name]
        self.assertEqual(builder['build_args']['FORCE_BUILD'], 'on')
        self.assertEqual(
            builder['build_args']['ZSMERGE_VERSION'],
            self.pkg['build_args']['ZSMERGE_VERSION'],
        )

    def test_dependencies_resolve(self):
        # each entry of `depends` must name a package the scanner can find,
        # otherwise the build chain breaks at dependency resolution time
        resolved = find_packages(self.pkg['depends'])
        for dep in self.pkg['depends']:
            self.assertTrue(
                any(dep == name or name.startswith(dep + ':') for name in resolved),
                f'unresolved dependency: {dep}',
            )

    def test_listed_in_attention_group(self):
        grouped = group_packages(find_packages('*'), 'group')['attention']
        self.assertIn(f'zsmerge:{VERSION}', grouped)

    def test_dockerfile_chains_into_build_pipeline(self):
        with open(DOCKERFILE) as f:
            lines = [
                line.strip() for line in f if line.strip() and not line.startswith('#')
            ]

        self.assertEqual(lines[0], 'ARG BASE_IMAGE')
        self.assertEqual(lines[1], 'FROM ${BASE_IMAGE}')


if __name__ == '__main__':
    unittest.main()

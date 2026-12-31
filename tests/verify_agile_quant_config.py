import os
import sys
import unittest

# allow running from the repo root like tests/verify_triton_config.py
sys.path.append('.')

from jetson_containers import packages


def as_list(value):
    if not value:
        return []
    return value if isinstance(value, list) else [value]


class TestAgileQuantConfig(unittest.TestCase):
    """
    Verify that the agile-quant package (packages/llm/agile-quant) integrates
    with the build system's package discovery the same way awq and gptqmodel
    do - i.e. it's discoverable by name/alias, its dependency chain resolves
    within the package graph, and the files referenced by its metadata exist.
    """

    @classmethod
    def setUpClass(cls):
        cls.variants = packages.find_packages(['agile-quant'])
        cls.pkg = cls.variants['agile-quant:0.1.0']

    def test_discovered_by_alias(self):
        self.assertEqual(sorted(self.variants.keys()), ['agile-quant:0.1.0'])
        self.assertIn('agile-quant', as_list(self.pkg.get('alias')))

    def test_builder_variant(self):
        builders = packages.find_packages(['agile-quant:builder'])
        self.assertEqual(len(builders), 1)

        builder = list(builders.values())[0]
        self.assertEqual(builder['name'], 'agile-quant:0.1.0-builder')
        self.assertEqual(builder['build_args']['FORCE_BUILD'], 'on')
        self.assertEqual(
            builder['build_args']['AGILE_QUANT_REPO'],
            self.pkg['build_args']['AGILE_QUANT_REPO'],
        )

    def test_build_args(self):
        self.assertEqual(
            self.pkg['build_args']['AGILE_QUANT_REPO'], 'shawnricecake/agile-quant'
        )
        self.assertEqual(self.pkg['build_args']['AGILE_QUANT_BRANCH'], 'master')
        self.assertEqual(self.pkg['build_args']['AGILE_QUANT_VERSION'], '0.1.0')

    def test_dependency_chain_resolves(self):
        self.assertIn('transformers', as_list(self.pkg.get('depends')))
        for dep in as_list(self.pkg.get('depends')):
            self.assertTrue(
                packages.find_packages([dep]), f"unresolved dependency: {dep}"
            )

    def test_metadata_files_exist(self):
        self.assertEqual(self.pkg['group'], 'llm')

        for key in ('dockerfile', 'test', 'docs'):
            for filename in as_list(self.pkg.get(key)):
                path = os.path.join(self.pkg['path'], filename)
                self.assertTrue(os.path.isfile(path), f"missing {key} file: {path}")

        for filename in ('build.sh', 'install.sh', 'quantize.py'):
            self.assertTrue(os.path.isfile(os.path.join(self.pkg['path'], filename)))

    def test_dockerfile_chains_from_base_image(self):
        # every package Dockerfile must start with ARG BASE_IMAGE / FROM ${BASE_IMAGE}
        # so it chains correctly in the dependency build pipeline
        with open(os.path.join(self.pkg['path'], self.pkg['dockerfile'])) as f:
            body = ''.join(line for line in f if not line.startswith('#'))

        self.assertIn('ARG BASE_IMAGE', body)
        self.assertIn('FROM ${BASE_IMAGE}', body)


if __name__ == '__main__':
    unittest.main()

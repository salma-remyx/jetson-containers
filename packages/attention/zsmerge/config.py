from jetson_containers import CUDA_VERSION
from packaging.version import Version


def zsmerge(version, requires=None, default=False):
    pkg = package.copy()

    if requires:
        pkg['requires'] = requires

    pkg['name'] = f'zsmerge:{version}'

    pkg['build_args'] = {
        'ZSMERGE_VERSION': version,
    }

    builder = pkg.copy()

    builder['name'] = f'zsmerge:{version}-builder'
    builder['build_args'] = {**pkg['build_args'], **{'FORCE_BUILD': 'on'}}

    if default:
        pkg['alias'] = 'zsmerge'
        builder['alias'] = 'zsmerge:builder'

    return pkg, builder


package = [
    zsmerge('0.1.0', default=(CUDA_VERSION >= Version('12.6'))),
]

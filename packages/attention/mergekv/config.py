from jetson_containers import CUDA_VERSION
from packaging.version import Version


def mergekv(version, requires=None, default=False):
    pkg = package.copy()

    if requires:
        pkg['requires'] = requires

    pkg['name'] = f'mergekv:{version}'

    pkg['build_args'] = {
        'MERGEKV_VERSION': version,
    }

    builder = pkg.copy()

    builder['name'] = f'mergekv:{version}-builder'
    builder['build_args'] = {**pkg['build_args'], **{'FORCE_BUILD': 'on'}}

    if default:
        pkg['alias'] = 'mergekv'
        builder['alias'] = 'mergekv:builder'

    return pkg, builder


package = [
    mergekv('main', default=(CUDA_VERSION >= Version('12.6'))),
]

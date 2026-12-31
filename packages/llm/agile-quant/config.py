def agile_quant(version, branch=None, default=False):
    pkg = package.copy()

    pkg['name'] = f'agile-quant:{version}'

    if not branch:
        branch = version

    pkg['build_args'] = {
        'AGILE_QUANT_REPO': 'shawnricecake/agile-quant',
        'AGILE_QUANT_BRANCH': branch,
        'AGILE_QUANT_VERSION': version,
    }

    builder = pkg.copy()

    builder['name'] = f'agile-quant:{version}-builder'
    builder['build_args'] = {**pkg['build_args'], **{'FORCE_BUILD': 'on'}}

    if default:
        pkg['alias'] = 'agile-quant'
        builder['alias'] = 'agile-quant:builder'

    return pkg, builder


package = [
    agile_quant('0.1.0', branch='master', default=True),
]

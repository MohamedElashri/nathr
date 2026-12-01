project('nathr', 'cpp', version: '0.12.0', meson_version: '>=1.3.0',
  default_options: ['buildtype=release', 'cpp_std=c++20', 'warning_level=3',
                    'default_library=static'])

if host_machine.system() != 'linux' or host_machine.cpu_family() != 'x86_64'
  error('Nathr requires x86-64 Linux')
endif
cpp = meson.get_compiler('cpp')
if not ((cpp.get_id() == 'gcc' and cpp.version().version_compare('>=12')) or
        (cpp.get_id() == 'clang' and cpp.version().version_compare('>=16')))
  error('Nathr requires GCC 12+ or Clang 16+')
endif

add_project_arguments('-march=x86-64', '-ffp-contract=off', language: 'cpp')
if get_option('fuzzers')
  if cpp.get_id() != 'clang' or get_option('b_sanitize') != 'none'
    error('Fuzzers require Clang and -Db_sanitize=none')
  endif
  add_project_arguments('-fsanitize=fuzzer-no-link,address,undefined',
    '-fno-omit-frame-pointer', language: 'cpp')
  add_project_link_arguments('-fsanitize=address,undefined', language: 'cpp')
endif

threads = dependency('threads')
icu = [dependency('icu-uc', version: '>=70', method: 'pkg-config'),
       dependency('icu-i18n', version: '>=70', method: 'pkg-config')]
icu_version = icu[0].version()
icu_major = icu_version.split('.')[0]
next_icu_major = (icu_major.to_int() + 1).to_string()
icu_prefix = icu[0].get_variable(pkgconfig: 'prefix')
icu_libdir = icu[0].get_variable(pkgconfig: 'libdir')
icu_rpath = ''
if icu_prefix not in ['/usr', '/']
  icu_rpath = icu_libdir
endif
headers = include_directories('include')
private_headers = [include_directories('src'), include_directories('third_party/json', is_system: true)]
avx2 = static_library('nathr-avx2', 'src/backend/cpu/x86/avx2.cpp',
  include_directories: [headers, private_headers],
  cpp_args: ['-mavx2'], pic: true)

engine = library('nathr',
  'src/core/input.cpp',
  'src/core/sha256.cpp',
  'src/formats/gguf.cpp',
  'src/formats/safetensors.cpp',
  'src/quantization/decoders.cpp',
  'src/backend/cpu/scalar.cpp',
  'src/backend/cpu/kernels.cpp',
  'src/backend/cpu/thread_pool.cpp',
  'src/models/model.cpp',
  'src/models/lora.cpp',
  'src/models/llama/config.cpp',
  'src/models/llama/model.cpp',
  'src/models/gpt2/model.cpp',
  'src/models/bert/model.cpp',
  'src/models/t5/model.cpp',
  'src/runtime/session.cpp',
  'src/runtime/generation.cpp',
  'src/runtime/batch.cpp',
  'src/tokenizer/tokenizer.cpp',
  'src/tokenizer/subword.cpp',
  include_directories: [headers, private_headers],
  dependencies: [threads, icu], link_whole: avx2,
  version: meson.project_version(), soversion: meson.project_version().split('.')[0],
  install: true, install_rpath: icu_rpath,
)
nathr_dep = declare_dependency(link_with: engine, include_directories: headers,
  dependencies: [threads, icu])
meson.override_dependency('nathr', nathr_dep)

python = import('python').find_installation('python3')
if not python.language_version().version_compare('>=3.10')
  error('Nathr requires Python 3.10+')
endif

prefix = get_option('prefix')
bindir = get_option('bindir')
libdir = get_option('libdir')
includedir = get_option('includedir')
datadir = get_option('datadir')
docdir = datadir / 'doc' / 'nathr'
fs = import('fs')
relative_path = [python, '-c', 'import os, sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))']
data_path = prefix / datadir / 'nathr'
rpaths = []
if icu_rpath != ''
  rpaths += icu_rpath
endif
if not fs.is_absolute(bindir) and not fs.is_absolute(datadir)
  data_path = run_command(relative_path, data_path, prefix / bindir, check: true).stdout().strip()
endif
if get_option('default_library') != 'static' and not fs.is_absolute(bindir) and not fs.is_absolute(libdir)
  rpaths += '$ORIGIN/' + run_command(relative_path, prefix / libdir, prefix / bindir, check: true).stdout().strip()
endif

web = files('apps/web/index.html', 'apps/web/app.css', 'apps/web/app.js')
frontend = files('apps/model_store.py', 'apps/bench_serve.py', 'apps/serving_metrics.py', 'apps/update.py', 'install.sh')
manifest = files('models/manifest.json')
serve = fs.copyfile('apps/serve.py', 'nathr-serve.py', install: true, install_dir: bindir, install_mode: 'rw-r--r--')
stage_files = []
foreach directory, assets : {'nathr-web': web, 'nathr-data': frontend, 'nathr-data/models': manifest}
  foreach asset : assets
    stage_files += [directory, asset]
  endforeach
endforeach
stage = custom_target('runtime-assets',
  output: 'runtime-assets.stamp',
  command: [python, files('apps/stage-assets.py'), '@OUTPUT@', stage_files],
)

cli = executable('nathr', 'apps/nathr.cpp', 'apps/batch.cpp', 'apps/requests.cpp', 'apps/structured.cpp',
  dependencies: nathr_dep, include_directories: private_headers,
  cpp_args: ['-DNATHR_VERSION="' + meson.project_version() + '"', '-DNATHR_BIN_TO_DATA="' + data_path + '"'],
  link_depends: [stage, serve], install: true, install_rpath: ':'.join(rpaths),
)

install_data(web, install_dir: bindir / 'nathr-web')
install_data(frontend, install_dir: datadir / 'nathr')
install_data(manifest, install_dir: datadir / 'nathr' / 'models')
install_data('setup.sh', install_mode: 'rwxr-xr-x', install_dir: datadir / 'nathr')
install_subdir('include/nathr', install_dir: includedir)
install_data('LICENSE', install_dir: docdir)
install_data('third_party/json/LICENSE.MIT', 'src/tokenizer/LICENSE.unicode',
  'src/quantization/LICENSE.ggml', install_dir: docdir / 'licenses')

pkg = import('pkgconfig')
pkg.generate(engine, name: 'nathr', description: 'Local inference engine',
  requires_private: ['icu-uc >= ' + icu_major, 'icu-uc < ' + next_icu_major,
                     'icu-i18n >= ' + icu_major, 'icu-i18n < ' + next_icu_major],
  libraries_private: '-pthread')

cmake_includes = run_command(relative_path, prefix / includedir, prefix / libdir, check: true).stdout().strip()
cmake_data = configuration_data({'INCLUDE_FROM_LIB': cmake_includes, 'VERSION': meson.project_version(),
                                  'ICU_MAJOR': icu_major})
configure_file(input: 'cmake/nathrMesonConfig.cmake.in', output: 'nathrConfig.cmake',
  configuration: cmake_data, install_dir: libdir / 'cmake/nathr')
configure_file(input: 'cmake/nathrMesonVersion.cmake.in', output: 'nathrConfigVersion.cmake',
  configuration: cmake_data, install_dir: libdir / 'cmake/nathr')

fixtures = meson.project_source_root() / 'tests/fixtures'
fixture_arg = '-DNATHR_FIXTURES="' + fixtures + '"'
if get_option('tests')
  fast = executable('nathr_tests', 'tests/runtime.cpp', 'tests/allocation_counter.cpp',
    dependencies: nathr_dep, include_directories: private_headers, cpp_args: fixture_arg)
  test('runtime', fast, suite: 'fast', timeout: 120)
  test('serve', python, args: ['-B', files('tests/serve.py'), cli, fixtures],
    depends: [stage, serve], suite: 'fast', timeout: 60)
  test('lora', python, args: ['-B', files('tests/lora.py'), cli, fixtures], suite: 'fast', timeout: 60)

  cmake = find_program('cmake', required: false)
  if cmake.found()
    test('cli', cmake,
      args: [ '-DNATHR_BIN=' + cli.full_path(), '-DNATHR_FIXTURES=' + fixtures,
              '-P', files('tests/cli.cmake') ],
      depends: cli, suite: 'fast', timeout: 120)
    meson_program = run_command(python, '-c', 'import shutil; print(shutil.which("meson") or "")',
      check: true).stdout().strip()
    if meson_program != '' and get_option('b_sanitize') == 'none' and not get_option('fuzzers') and not (
        fs.is_absolute(bindir) or fs.is_absolute(libdir) or fs.is_absolute(datadir) or fs.is_absolute(includedir))
      test('install', cmake,
        args: ['-DNATHR_MESON=' + meson_program, '-DNATHR_PREFIX=' + prefix,
               '-DNATHR_BUILD_DIR=' + meson.project_build_root(), '-DNATHR_SOURCE_DIR=' + meson.project_source_root(),
               '-DNATHR_CXX=' + cpp.cmd_array()[-1], '-DNATHR_CONFIG=Release', '-DNATHR_ICU_ROOT=' + icu_prefix,
               '-DNATHR_PYTHON=' + python.full_path(), '-DNATHR_VERSION=' + meson.project_version(),
               '-DNATHR_BINDIR=' + bindir, '-DNATHR_DATADIR=' + datadir, '-DNATHR_DOCDIR=' + docdir,
               '-P', files('tests/install.cmake')],
        depends: [cli, stage, serve], suite: 'packaging', timeout: 120)
    endif
  endif
endif

if get_option('fuzzers')
  foreach kind : ['safetensors', 'gguf', 'tokenizer', 'quant']
    executable('nathr_fuzz_' + kind, 'tests/fuzz.cpp',
      cpp_args: [fixture_arg, '-DNATHR_FUZZ_' + kind], link_args: '-fsanitize=fuzzer',
      dependencies: nathr_dep, include_directories: private_headers)
  endforeach
endif

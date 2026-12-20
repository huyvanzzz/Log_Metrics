from internvl_benchmark.scoring import _meteor_command


def test_colab_jvm_warnings_go_to_stderr():
    identity = dict(java_path='java', meteor_jar='meteor.jar',
                    java_version='[warning][os,container] Cgroup\nopenjdk version "17.0.12"')
    args = _meteor_command(identity)
    assert args[1:3] == ['-Xlog:disable', '-Xlog:all=warning:stderr']
    assert args[-6:] == ['-', '-', '-stdio', '-l', 'en', '-norm']


def test_java_8_does_not_get_unified_logging_flags():
    identity = dict(java_path='java', meteor_jar='meteor.jar', java_version='java version "1.8.0_441"')
    assert _meteor_command(identity)[:4] == ['java', '-Xmx2G', '-jar', 'meteor.jar']

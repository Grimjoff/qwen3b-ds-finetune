from modelquant.provenance import git_commit, lib_versions, provenance


def test_git_commit_format():
    c = git_commit()
    assert c == "unknown" or len(c.split("+")[0]) == 40


def test_lib_versions_skips_missing():
    v = lib_versions(("pytest", "definitely-not-installed-pkg"))
    assert "pytest" in v and "definitely-not-installed-pkg" not in v


def test_provenance_keys():
    assert {"git_commit", "python", "lib_versions"} <= set(provenance())

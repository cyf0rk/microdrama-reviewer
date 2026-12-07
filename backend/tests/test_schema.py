from reviewer.schema import Issue, format_timecode


def test_format_timecode():
    assert format_timecode(65.04) == "1:05.0"
    assert format_timecode(5.6) == "0:05.6"
    assert format_timecode(0) == "0:00.0"
    assert format_timecode(125.96) == "2:06.0"


def test_issue_derives_timecode():
    issue = Issue(time=65.04, category="audio", description="x", severity="minor")
    assert issue.timecode == "1:05.0"
    assert issue.confidence is None and issue.source is None


def test_issue_keeps_given_timecode():
    issue = Issue(time=1.0, timecode="9:99.9", category="audio", description="x", severity="critical")
    assert issue.timecode == "9:99.9"

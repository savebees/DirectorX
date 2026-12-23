from directorx.rendering import fonts


def test_choose_subtitle_font_prefers_an_installed_configured_font(monkeypatch) -> None:
    monkeypatch.setattr(fonts, "available_font_families", lambda: {"hiragino sans gb"})

    assert fonts.choose_subtitle_font("Hiragino Sans GB", ["Noto Sans CJK SC"]) == (
        "Hiragino Sans GB"
    )


def test_choose_subtitle_font_falls_back_to_an_installed_family(monkeypatch) -> None:
    monkeypatch.setattr(fonts, "available_font_families", lambda: {"noto sans cjk sc"})

    assert (
        fonts.choose_subtitle_font(
            "Missing Font", ["Hiragino Sans GB", "Noto Sans CJK SC"]
        )
        == "Noto Sans CJK SC"
    )


def test_choose_subtitle_font_reports_missing_when_nothing_matches(monkeypatch) -> None:
    monkeypatch.setattr(fonts, "available_font_families", lambda: set())

    assert fonts.choose_subtitle_font("Missing Font", ["Also Missing"]) is None


def test_choose_subtitle_font_uses_first_candidate_when_probing_is_unavailable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(fonts, "available_font_families", lambda: None)

    assert fonts.choose_subtitle_font(None, ["Noto Sans CJK SC"]) == (
        "Noto Sans CJK SC"
    )

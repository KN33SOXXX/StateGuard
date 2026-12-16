import pytest
from scripts.stage8b_v2_plan import schedule, derive


def rows(**counts):
    return [dict(id=f'{k}-{i}', domain=k, related_apps=[k]) for k, n in counts.items() for i in range(n)]


def test_diversity_no_duplicate_or_office_jobs():
    b = rows(multi_apps=17, os=4, vs_code=2, thunderbird=1, vlc=1)
    a = rows(multi_apps=5, libreoffice_calc=14, libreoffice_impress=16)
    for row in b[:4]:
        row['related_apps'].append('libreoffice_writer')
    batches, native = schedule(b, a)
    assert [len(g) for g in batches] == [4, 10, 11]
    assert [r['domain'] for r in batches[0]] == ['os', 'vs_code', 'vlc', 'multi_apps']
    assert batches[0][-1] == b[4]
    assert batches[1]+batches[2] == [r for r in b if r not in batches[0]]
    assert native == [a[:5]]
    with pytest.raises(ValueError):
        schedule([b[1], *b[1:]], a)
    with pytest.raises(ValueError):
        schedule(b, a[:-1])


def test_roster_digest_is_pinned(tmp_path):
    (tmp_path/'manifests').mkdir()
    (tmp_path/'manifests/oec_25.json').write_text('{}')
    with pytest.raises(ValueError):
        derive(tmp_path)


def test_shared_teacher_allowance_v2_is_not_the_8b_cap():
    from scripts.stage8b_native import shared_debit
    cfg = dict(stage='8B-v2', teacher_http_limit=300, oec_teacher_reserved=1500,
               combined_teacher_http_limit=1800)
    assert shared_debit(cfg, 300) == 1800
    with pytest.raises(ValueError):
        shared_debit(cfg, 301)
    with pytest.raises(ValueError):
        shared_debit(dict(cfg, combined_teacher_http_limit=2600), 0)

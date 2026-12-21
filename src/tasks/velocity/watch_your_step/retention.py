"""Development telemetry and the best evaluated pair. Never mutate training weights."""
import shutil
from .common.checkpoint import sha256


def record(out, state, report, path):
    """Called after Curriculum.assess has verified the complete manifest."""
    rows = report['summaries']
    wins = sum(row['successes'] for row in rows.values())
    total = sum(row['denominator'] for row in rows.values())
    if (not report['complete_suite'] or report['invalid_count']
            or report['watch_your_step_suite'] != 'development'
            or report['level'] != state['curriculum']['level']
            or not total or total != report['denominator'] or wins != report['successes']
            or any(r['denominator'] != 20 or not 0 <= r['successes'] <= 20 for r in rows.values())
            or sha256(path) != report['checkpoint_sha256']):
        raise ValueError('inconsistent development report')
    best = state.get('best')
    if not best or wins*best['denominator'] > best['successes']*total:
        temporary = out/'best.pt.tmp'
        shutil.copyfile(path, temporary)
        temporary.replace(out/'best.pt')
        state['best'] = dict(round=state['round'], level=report['level'],
                             successes=wins, denominator=total, sha256=report['checkpoint_sha256'])
    return {gid:r['successes']/r['denominator'] for gid,r in rows.items()}

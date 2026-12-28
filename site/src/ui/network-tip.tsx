import { routeTo } from '../engine/network';
import { available, rustDegrees } from '../engine/pieces';
import { Silhouette } from './graphics';
import { Navigation } from './navigation';
import { NetworkFocus } from './network-focus';
import { PERIOD, phase } from './network-layout';
import { BoardPreview, PositionPreview } from './position-preview';
import { StateFacts, clearLabel } from './state-info';

export function NetworkTip() {
  const { hover, group, active } = NetworkFocus.get();
  const { scene, archive, index, indexNotice } = Navigation.get();

  if (group && hover) {
    const current = group.id === active ? scene?.current : undefined;
    const pieces = `${available(group.remaining).join(' ')} available`;
    const hoveredPhase = phase(group.id);
    const count = archive?.groups[group.id]?.count;
    const draw =
      index.status === 'standalone' && !hover.edge && !current ? routeTo(active, group.id) : undefined;

    return (
      <div
        className="tip"
        style={{
          left: Math.max(6, Math.min(innerWidth - 286, hover.x + 14)),
          top: Math.max(6, Math.min(innerHeight - 170, hover.y + 14)),
        }}
      >
        {hover.edge ? (
          <>
            <svg width="72" height="68" viewBox="-36 -34 72 68" aria-hidden="true">
              <Silhouette size={50} placement={hover.edge} phase="settled" />
            </svg>
            <div>
              <b>Draw {hover.edge.piece}</b>
              <span>
                Column {hover.edge.move.column} ·{' '}
                {rustDegrees(hover.edge.piece, hover.edge.move.rotation)}°
              </span>
              {hover.edge.lines > 0 && <span>{clearLabel(hover.edge.lines)}</span>}
              <StateFacts id={hover.edge.to} board={hover.edge.after.board} />
            </div>
          </>
        ) : (
          <>
            {current ? (
              <BoardPreview node={current} />
            ) : (
              archive && !!count && <PositionPreview key={group.id} group={group.id} index={0} />
            )}
            <div>
              <b>{current ? 'Current position' : pieces}</b>
              {current && <span>{pieces}</span>}
              {!current && (!archive || !count) && <span>Cell class {hoveredPhase.residue}</span>}
              <span>
                Bag {hoveredPhase.bag + 1} · Draw {hoveredPhase.draw + 1} of {PERIOD}
              </span>
              {archive && (
                <span>
                  {count
                    ? `${count.toLocaleString('en-US')} distinct boards${archive.complete ? '' : ' indexed'}`
                    : 'Outside the indexed preview'}
                </span>
              )}
              {!!draw?.length && <span>Draw {draw.join(' ')}</span>}
              {!current && indexNotice && <span>{indexNotice}</span>}
            </div>
          </>
        )}
      </div>
    );
  }
}

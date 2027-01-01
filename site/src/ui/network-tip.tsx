import { routeTo } from '../engine/network';
import { available, rustDegrees } from '../engine/pieces';
import type { Edge } from '../engine/routes';
import { Navigation } from './navigation';
import { NetworkFocus } from './network-focus';
import { PERIOD, phase } from './network-layout';
import { BoardPreview, PositionPreview } from './position-preview';
import { StateFacts, clearLabel } from './state-info';

function EdgeTip({ edge }: { edge: Edge }) {
  const { piece, move, lines, to, after } = edge;
  return (
    <>
      <BoardPreview edge={edge} />
      <div>
        <b>Draw {piece}</b>
        <span>Column {move.column} · {rustDegrees(piece, move.rotation)}°</span>
        {lines > 0 && <span>{clearLabel(lines)}</span>}
        <StateFacts id={to} board={after.board} />
      </div>
    </>
  );
}

function GroupTip({ id, remaining }: { id: number; remaining: number }) {
  const { active } = NetworkFocus.get();
  const { displayed, archive, index, indexNotice } = Navigation.get();
  const current = id === active ? displayed?.current : undefined;
  const pieces = `${available(remaining).join(' ')} available`;
  const { bag, draw, residue } = phase(id);
  const count = archive?.groups[id]?.count;
  const route = index.status === 'standalone' && !current ? routeTo(active, id) : undefined;

  return (
    <>
      {current ? (
        <BoardPreview node={current} />
      ) : (
        archive && !!count && <PositionPreview key={id} group={id} index={0} />
      )}
      <div>
        <b>{current ? 'Current position' : pieces}</b>
        {current && <span>{pieces}</span>}
        {!current && !count && <span>Cell class {residue}</span>}
        <span>Bag {bag + 1} · Draw {draw + 1} of {PERIOD}</span>
        {archive && (
          <span>
            {count
              ? `${count.toLocaleString('en-US')} distinct boards${archive.complete ? '' : ' indexed'}`
              : 'Outside the indexed preview'}
          </span>
        )}
        {!!route?.length && <span>Draw {route.join(' ')}</span>}
        {!current && indexNotice && <span>{indexNotice}</span>}
      </div>
    </>
  );
}

export function NetworkTip() {
  const { hover, group } = NetworkFocus.get();
  if (!group || !hover) return null;

  const left = Math.max(6, Math.min(innerWidth - 286, hover.x + 14));
  const top = Math.max(6, Math.min(innerHeight - 170, hover.y + 14));
  return (
    <div className="tip" style={{ left, top }}>
      {hover.edge ? (
        <EdgeTip edge={hover.edge} />
      ) : (
        <GroupTip id={group.id} remaining={group.remaining} />
      )}
    </div>
  );
}

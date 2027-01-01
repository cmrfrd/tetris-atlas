import { Component, ref } from '@expressive/mvc';
import { Check, Copy } from 'lucide-react';
import { memo, type CSSProperties } from 'react';
import { cellCount, COLUMNS, type Board } from '../engine/board';
import { available, type Piece } from '../engine/pieces';
import type { Vertex } from '../engine/routes';
import { Action } from './action';
import { Help } from './help';
import { PIECE_COLOR } from './tokens';

const COPY_FEEDBACK_MS = 1300;

export function clearLabel(lines: number) {
  return lines ? `Clears ${lines} ${lines === 1 ? 'row' : 'rows'}` : undefined;
}

function congruence(cells: number) {
  return `≡ ${cells % COLUMNS} (mod ${COLUMNS})`;
}

function CellClass({ board }: { board: Board }) {
  const cells = cellCount(board);
  return (
    <>
      <span className="cell-count">{cells}</span> {congruence(cells)}
    </>
  );
}

export function stateLabel(id: string, board: Board) {
  const cells = cellCount(board);
  return `State ID ${id} · Cell count ${cells} ${congruence(cells)}`;
}

class CopyId extends Component {
  id!: string;
  game = false;
  text = ref<HTMLSpanElement>();
  private feedback?: { id: string; message: string };

  protected new() {
    this.get(({ feedback }) => {
      if (!feedback) return;
      const timer = window.setTimeout(() => (this.feedback = undefined), COPY_FEEDBACK_MS);
      return () => window.clearTimeout(timer);
    });
  }

  private async copy() {
    const { id, text } = this;
    const digits = text.current;
    if (!digits) return;
    try {
      await navigator.clipboard.writeText(id);
      if (text.current === digits) this.feedback = { id, message: 'Copied' };
    } catch {
      // A local file or plain HTTP site may not have clipboard access.
      if (text.current !== digits) return;
      window.getSelection()?.selectAllChildren(digits);
      this.feedback = { id, message: 'Select and copy the ID' };
    }
  }

  render() {
    const { id, game, text, feedback, copy } = this;
    const label = game ? 'Copy game state ID' : 'Copy state ID';
    const split = Math.ceil(id.length / 2);
    const status = feedback?.id === id ? feedback.message : '';
    return (
      <Action
        className="copy-id"
        aria-label={label}
        aria-description={id}
        style={{ '--columns': game ? id.length : split } as CSSProperties}
        hint={status || 'Copy state ID'}
        onClick={copy}
      >
        {/* A native text selection must end when the board changes. */}
        <span key={id} ref={text} className="id-digits">
          {id.slice(0, split)}
          {!game && <wbr />}
          {id.slice(split)}
        </span>
        {status === 'Copied' ? <Check /> : <Copy />}
        <span role="status" className={game && status === 'Copied' ? 'sr-only' : 'copy-feedback'}>
          {status}
        </span>
      </Action>
    );
  }
}

export const StateNumber = memo(function StateNumber({
  id,
  game = false,
}: {
  id: string;
  game?: boolean;
}) {
  return (
    <span className="state-number" data-state-id={id}>
      <span className="control-label">
        State ID
        <Help title="What is a state ID?">
          <p>
            A State ID combines the occupied board cells and the remaining bag. The same board with
            different bags has different IDs.
          </p>
          <code className="state-formula">base32((pack(board) &lt;&lt; 7n) | bag)</code>
          <p>
            Each column keeps its height and holes. The shift leaves seven bits for the bag, one for
            each piece. Base32 shortens the result.
          </p>
          <p>
            An empty board with a full bag is <strong>3Z</strong>.
          </p>
        </Help>
      </span>
      <CopyId id={id} game={game} />
    </span>
  );
});

/** The same position details apply to live play and indexed boards. */
export const BoardHeading = memo(function BoardHeading({
  node,
  playing,
}: {
  node: Vertex;
  playing?: Piece;
}) {
  const { board, remaining } = node.state;
  return (
    <div className="board-heading" aria-label="Position details" role="group">
      <div className="bag">
        <span className="control-label">
          <span>
            <span>Remaining </span>bag
          </span>
          <Help title="What is the remaining bag?">
            <p>
              These pieces can be drawn next, in any order. Each arrow shows what happens if you
              draw that piece.
            </p>
            <p>
              Each piece appears once per bag. After the last draw, all seven are available again.
            </p>
          </Help>
        </span>
        <span className="bag-name">
          {available(remaining).map((piece) => (
            <span
              key={piece}
              aria-current={playing === piece || undefined}
              style={playing === piece ? { background: PIECE_COLOR[piece] } : undefined}
            >
              {piece}{' '}
            </span>
          ))}
        </span>
      </div>
      <StateNumber id={node.id} />
      <div className="classification">
        <span className="control-label">
          Cell class
          <Help title="What is a cell class?">
            <p>The cell class is the remainder when you divide the occupied cell count by ten.</p>
            <p>
              Each piece adds four cells and each line clear removes ten, so the only classes are 0,
              2, 4, 6 and 8.
            </p>
            <p>
              For each remaining bag, the Atlas groups boards into five cell classes so a search can
              skip the other four.
            </p>
          </Help>
        </span>
        <span className="board-residue">
          <CellClass board={board} />
        </span>
      </div>
    </div>
  );
});

export function StateFacts({
  id,
  board,
  remaining,
}: {
  id: string;
  board: Board;
  remaining?: number;
}) {
  return (
    <div className="state-facts" data-state-id={id}>
      <span>
        State ID <b>{id}</b>
      </span>
      {remaining !== undefined && (
        <span>
          Remaining bag <b>{available(remaining).join(' ')}</b>
        </span>
      )}
      <span>
        Cell class{' '}
        <b>
          <CellClass board={board} />
        </b>
      </span>
    </div>
  );
}

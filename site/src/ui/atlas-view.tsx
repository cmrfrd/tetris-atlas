import { Component } from '@expressive/mvc';
import { Camera } from './camera';
import { BoardHeading } from './state-info';
import { Inspection } from './inspection';
import { DrawTree } from './draw-tree';
import { Neighborhood } from './neighborhood';
import { PositionBrowser } from './position-browser';

/** Closing Interactive releases its reads and camera together. */
export class AtlasView extends Component {
  inspection = new Inspection();
  camera = new Camera({ mode: 'inspector' });
  tree = new DrawTree();

  render() {
    const {
      visible,
      next,
      live,
      groupId,
      issue,
      retry,
      game: {
        playing,
        navigation: { pending },
      },
    } = this.inspection;

    return (
      <section
        className="detail"
        aria-label="Explore individual positions"
        data-group={groupId}
        data-live={live}
      >
        <div className="detail-heading">
          <BoardHeading node={visible} playing={next?.piece} />
        </div>
        <Neighborhood />
        {issue && (
          <span role="status" className="detail-issue">
            <span>{issue}</span>
            <button onClick={retry}>Retry</button>
          </span>
        )}
        {pending === 'inspect' && (
          <span className="loading" role="status">
            Opening position…
          </span>
        )}
        {/* Keep the search trigger mounted when an ID opens a different bag. */}
        <PositionBrowser key={playing ? 'playback' : 'paused'} />
      </section>
    );
  }
}

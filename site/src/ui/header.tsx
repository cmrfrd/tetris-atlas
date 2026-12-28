import { Bot, Bug, Heart } from 'lucide-react';
import mark from '../../assets/atlas-mark.svg?inline';
import { Hint } from './action';
import { Help } from './help';
import { ThemeMenu } from './theme';

export const BUG_REPORT_URL = 'mailto:alex+atlas@taoa.io?subject=Tetris%20Atlas%20bug%20report';

function Contact() {
  return <a href="mailto:alex@taoa.io">alex@taoa.io</a>;
}

export function Header() {
  return (
    <header>
      <div className="brand">
        <img src={mark} alt="" width="42" height="36" />
        <h1>
          Tetris <i>Atlas</i>
        </h1>
        <span className="byline">
          Made with <Heart role="img" aria-label="love" /> by <Contact /> &amp;{' '}
          <Bot role="img" aria-label="robots" />
        </span>
      </div>
      <ThemeMenu />
      <Hint label="Report a bug">
        <a href={BUG_REPORT_URL} aria-label="Report a bug">
          <Bug aria-hidden="true" />
        </a>
      </Hint>
      <Help title="About Tetris Atlas" kind="about">
        <p>You’re watching a verified infinite game of Tetris.</p>
        <p>
          The Tetris Atlas is a site for exploring and interacting with this infinite game to better
          understand and investigate its structure.
        </p>
        <p>
          Feel free to watch the infinite game or hit pause and explore the proof interactively,
          piece by piece, to see the strategies’ next reply.
        </p>
        <h3>Which Tetris?</h3>
        <p>
          This game uses a{' '}
          <a href="https://tetris.wiki/Tetris_Guideline" target="_blank" rel="noreferrer">
            10 × 20 board
          </a>{' '}
          and the{' '}
          <a href="https://tetris.wiki/Random_Generator" target="_blank" rel="noreferrer">
            seven-bag rule
          </a>{' '}
          (the most common variant of Tetris).
        </p>
        <p>
          Each bag contains all seven pieces, which get picked at random. The bag is refilled when
          empty. The only choice the player has is to pick a rotation and column for a hard drop.
          There’s no piece holding or preview.
        </p>
        <h3>How it's built (WIP description)</h3>
        <ol>
          <li>
            Start with boards that might be safe at a refill. Require solid columns at most six
            cells high, at least one empty column and an even number of occupied cells.
          </li>
          <li>
            For each draw, find a safe drop that works for every order of the pieces left. Use all
            20 rows if needed, but end the bag on a board in the set.
          </li>
          <li>
            Remove boards that fail. Repeat until the set stops changing. The empty board remains,
            so the strategy works from the start and after every refill.
          </li>
          <li>
            Check all 638,824,629 positions reachable from empty. Every legal draw has a safe reply
            that leads to another checked position.
          </li>
        </ol>
        <h3>What does “solved” mean?</h3>
        <p>
          Solving Tetris means from the start of the game—no matter what pieces we’re given—we
          always have a way to place them without topping out.
        </p>
        <p>
          The Atlas is what’s called a “
          <a
            href="https://en.wikipedia.org/wiki/Solved_game#Weak_solution"
            target="_blank"
            rel="noreferrer"
          >
            weak solution
          </a>
          ,” meaning it is “a” solution for Tetris, not “the” solution to Tetris.
        </p>
        <p>
          There are likely more optimal and interesting solutions out there! Let’s try and find
          them!
        </p>
        <p className="keys">
          Questions? Email <Contact />
        </p>
      </Help>
    </header>
  );
}

import '@expressive/react';
import { Component } from '@expressive/mvc';
import { createRoot } from 'react-dom/client';
import './styles.css';
import { ActionHint } from './ui/action';
import { BUG_REPORT_URL, Header } from './ui/header';
import { Explorer } from './ui/explorer';
import { Figure, Game } from './ui/scene';
import { Theme } from './ui/theme';

class Global extends Component {
  game = new Explorer();
  theme = new Theme();
}

function App() {
  return (
    <Global
      fallback={
        <p role="alert">
          The explorer couldn’t start. Please reload the page or{' '}
          <a href={BUG_REPORT_URL}>report a bug</a>.
        </p>
      }
    >
      <main>
        <Header />
        <Game />
        <Figure />
        <ActionHint />
      </main>
    </Global>
  );
}

createRoot(document.querySelector('#root')!).render(<App />);

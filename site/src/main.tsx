import '@expressive/react';
import { Component } from '@expressive/mvc';
import { createRoot } from 'react-dom/client';
import './styles.css';
import { ActionHint } from './ui/action';
import { BUG_REPORT_URL, Header } from './ui/header';
import { Explorer } from './ui/explorer';
import { Figure, Game } from './ui/scene';
import { applyTokens } from './ui/tokens';

function App() {
  return (
    <Component
      for={Explorer}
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
    </Component>
  );
}

applyTokens(document.documentElement);
createRoot(document.querySelector('#root')!).render(<App />);

import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import 'katex/dist/katex.min.css';
import { App, applyModuleRoute } from './App';
import { parseLocationHash, readInitialLocationHash } from './state/hashRouting';
import './styles/tokens.css';
import './styles/layout.css';
import './styles/views.css';
import './styles/home.css';

const initialHash = readInitialLocationHash();
if (initialHash) {
  applyModuleRoute(parseLocationHash(initialHash));
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

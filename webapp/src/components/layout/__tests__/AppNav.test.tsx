import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { AppNav } from '../AppNav';

describe('AppNav breadcrumb & next-module navigation', () => {
  it('renders brand, module switcher, section switcher, and Guide button', () => {
    const html = renderToStaticMarkup(
      <AppNav
        activeTab="module-1"
        activeSubpage={0}
        onSelectTab={() => {}}
        onSelectSubpage={() => {}}
        onOpenGuide={() => {}}
        forcedMenuOpen
      />,
    );
    expect(html).toContain('Uncertainty Quantification Lab');
    expect(html).toContain('Interactive Modules');
    expect(html).toContain('Home');
    expect(html).toContain('Guide');
    expect(html).not.toContain('planned modules');
  });

  it('omits Next: Module pill on the last currently published module', () => {
    const midHtml = renderToStaticMarkup(
      <AppNav
        activeTab="module-1"
        activeSubpage={1}
        onSelectTab={() => {}}
        onSelectSubpage={() => {}}
      />,
    );
    expect(midHtml).not.toContain('next-module-pill');

    const lastPublishedHtml = renderToStaticMarkup(
      <AppNav
        activeTab="module-1"
        activeSubpage={4}
        onSelectTab={() => {}}
        onSelectSubpage={() => {}}
      />,
    );
    expect(lastPublishedHtml).not.toContain('next-module-pill');
  });
});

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

  it('shows Next: Module 2 on the last section of Module 1 and omits it on the last published module', () => {
    const midHtml = renderToStaticMarkup(
      <AppNav
        activeTab="module-1"
        activeSubpage={1}
        onSelectTab={() => {}}
        onSelectSubpage={() => {}}
      />,
    );
    expect(midHtml).not.toContain('next-module-pill');

    const mod1LastHtml = renderToStaticMarkup(
      <AppNav
        activeTab="module-1"
        activeSubpage={4}
        onSelectTab={() => {}}
        onSelectSubpage={() => {}}
      />,
    );
    expect(mod1LastHtml).toContain('next-module-pill');
    expect(mod1LastHtml).toContain('href="#parametric"');
    expect(mod1LastHtml).toContain('Module 2');

    const lastPublishedHtml = renderToStaticMarkup(
      <AppNav
        activeTab="module-2"
        activeSubpage={11}
        onSelectTab={() => {}}
        onSelectSubpage={() => {}}
      />,
    );
    expect(lastPublishedHtml).not.toContain('next-module-pill');
  });
});

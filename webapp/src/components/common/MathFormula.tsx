import { useMemo } from 'react';
import katex from 'katex';

export interface MathFormulaProps {
  readonly tex: string;
  readonly block?: boolean;
  readonly className?: string;
}

export function MathFormula({ tex, block = false, className }: MathFormulaProps) {
  const html = useMemo(
    () =>
      katex.renderToString(tex, {
        displayMode: block,
        throwOnError: false,
        strict: 'ignore',
      }),
    [tex, block],
  );

  if (block) {
    return (
      <div
        className={className ? `math-block ${className}` : 'math-block'}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }
  return (
    <span
      className={className ? `math-inline ${className}` : 'math-inline'}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

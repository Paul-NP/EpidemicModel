import katex from 'katex';
import 'katex/dist/katex.min.css'

interface RenderedLatexProps {
  latex: string;
}

export function RenderedLatex({ latex }: RenderedLatexProps) {
  let rendered: string;
  try {
    rendered = katex.renderToString(latex, { throwOnError: false });
  } catch {
    rendered = 'error in LaTeX';
  }
  return <span dangerouslySetInnerHTML={{ __html: rendered }} />;
}

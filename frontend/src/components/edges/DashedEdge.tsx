import { memo } from 'react';
import { BaseEdge, EdgeProps, getBezierPath } from 'reactflow';

export interface DashedEdgeData {
  isInducibility?: boolean;
}

export const DashedEdge = memo(({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  style = {},
  markerEnd,
  selected,
  data,
}: EdgeProps<DashedEdgeData>) => {
  // Определяем тип ребра: по data или по strokeDasharray в style
  const isInducibility = data?.isInducibility || (style as any)?.strokeDasharray === '6 4';

  const [edgePath] = getBezierPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
  });

  // Обычное ребро: тёмно-серое, сплошное
  // Индуцированность: бледно-красное, пунктирное
  // Выделенное: яркая подсветка
  return (
    <BaseEdge
      id={id}
      path={edgePath}
      markerEnd={markerEnd}
      style={{
        ...style,
        stroke: isInducibility
          ? (selected ? '#dc2626' : '#fca5a5')
          : (selected ? '#1e40af' : (style as any).stroke || '#64748b'),
        strokeWidth: isInducibility
          ? (selected ? 3 : 2)
          : (selected ? 3 : (style as any).strokeWidth || 1.5),
        strokeDasharray: isInducibility ? '6 4' : 'none',
        transition: 'stroke 0.15s, stroke-width 0.15s',
      }}
    />
  );
});

export default DashedEdge;

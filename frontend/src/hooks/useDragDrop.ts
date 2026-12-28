import { useCallback } from 'react';
import { useFlowStore } from '@/store/flow-store';

export function useDragDrop() {
  const addNode = useFlowStore((s) => s.addNode);

  const handleDragStart = useCallback(
    (e: React.DragEvent<HTMLButtonElement>, type: 'stage' | 'flow') => {
      e.dataTransfer.setData('application/reactflow', type);
      e.dataTransfer.effectAllowed = 'move';
    },
    []
  );

  const handleDragOver = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      const type = e.dataTransfer.getData('application/reactflow') as 'stage' | 'flow';
      if (!type) return;

      // Получаем координаты в пространстве React Flow
      const reactFlowWrapper = (e.currentTarget as HTMLElement).closest('.react-flow__viewport');
      if (!reactFlowWrapper) return;

      const boundingRect = (e.currentTarget as HTMLElement).getBoundingClientRect();
      const x = e.clientX - boundingRect.left;
      const y = e.clientY - boundingRect.top;

      addNode(type, { x, y });
    },
    [addNode]
  );

  return { handleDragStart, handleDragOver, handleDrop };
}

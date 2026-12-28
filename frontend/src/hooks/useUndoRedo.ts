import { useEffect, useCallback } from 'react';
import { useFlowStore } from '@/store/flow-store';
import { useHistoryStore } from '@/store/history-store';
import { useModelStore } from '@/store/model-store';

export function useUndoRedo() {
  const nodes = useFlowStore((s) => s.nodes);
  const edges = useFlowStore((s) => s.edges);
  const push = useHistoryStore((s) => s.push);
  const undo = useHistoryStore((s) => s.undo);
  const redo = useHistoryStore((s) => s.redo);
  const markDirty = useModelStore((s) => s.markDirty);

  // Сохраняем состояние при каждом изменении узлов/рёбер
  useEffect(() => {
    const state = JSON.stringify({ nodes, edges });
    push(state);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nodes, edges, push]);

  const handleUndo = useCallback(() => {
    if (!useHistoryStore.getState().canUndo) return;
    undo();
    // Restore from history
    const state = useHistoryStore.getState().present;
    try {
      const parsed = JSON.parse(state);
      // We need to restore nodes/edges from the parsed state
      // This is handled by the history store's undo/redo
      markDirty();
    } catch {
      // Ignore parse errors
    }
  }, [undo, markDirty]);

  const handleRedo = useCallback(() => {
    if (!useHistoryStore.getState().canRedo) return;
    redo();
    markDirty();
  }, [redo, markDirty]);

  return { handleUndo, handleRedo };
}

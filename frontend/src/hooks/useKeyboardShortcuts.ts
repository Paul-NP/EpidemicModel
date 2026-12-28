import { useEffect, useCallback } from 'react';
import { useFlowStore } from '@/store/flow-store';
import { useHistoryStore } from '@/store/history-store';
import { useModelStore } from '@/store/model-store';
import { toast } from 'react-hot-toast';

export function useKeyboardShortcuts() {
  const removeNodes = useFlowStore((s) => s.removeNodes);
  const setSelectedNodeIds = useFlowStore((s) => s.setSelectedNodeIds);
  const copyNodes = useFlowStore((s) => s.copyNodes);
  const pasteNodes = useFlowStore((s) => s.pasteNodes);
  const markDirty = useModelStore((s) => s.markDirty);
  const undo = useHistoryStore((s) => s.undo);
  const redo = useHistoryStore((s) => s.redo);

  const handleDelete = useCallback(() => {
    const flowStore = useFlowStore.getState();
    if (flowStore.selectedNodeIds.length > 0) {
      removeNodes(flowStore.selectedNodeIds);
      markDirty();
      toast.success(`Удалено ${flowStore.selectedNodeIds.length} узл.`);
    }
  }, [removeNodes, markDirty]);

  const handleCopy = useCallback(() => {
    const copied = copyNodes();
    if (copied.length === 0) {
      toast.error('Ничего не выделено');
      return;
    }
    toast.success(`Скопировано ${copied.length} узл.`);
  }, [copyNodes]);

  const handlePaste = useCallback(() => {
    pasteNodes();
    markDirty();
    toast.success('Вставлено');
  }, [pasteNodes, markDirty]);

  const handleSelectAll = useCallback(() => {
    const allIds = useFlowStore.getState().nodes.map((n) => n.id);
    setSelectedNodeIds(allIds);
  }, [setSelectedNodeIds]);

  const handleUndo = useCallback(() => {
    if (!useHistoryStore.getState().canUndo) return;
    undo();
    useHistoryStore.getState().restoreFromPresent();
    markDirty();
    toast.success('Отменено');
  }, [undo, markDirty]);

  const handleRedo = useCallback(() => {
    if (!useHistoryStore.getState().canRedo) return;
    redo();
    useHistoryStore.getState().restoreFromPresent();
    markDirty();
    toast.success('Повторено');
  }, [redo, markDirty]);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Ignore if user is typing in an input/textarea
      const tag = (e.target as HTMLElement).tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
        // Allow Ctrl+Z/Y in inputs for undo/redo of form fields
        if (e.ctrlKey || e.metaKey) {
          if (e.key === 'z') { e.preventDefault(); handleUndo(); return; }
          if (e.key === 'y') { e.preventDefault(); handleRedo(); return; }
        }
        return;
      }

      if (e.ctrlKey || e.metaKey) {
        switch (e.key.toLowerCase()) {
          case 'z':
            if (e.shiftKey) {
              e.preventDefault();
              handleRedo();
            } else {
              e.preventDefault();
              handleUndo();
            }
            break;
          case 'y':
            e.preventDefault();
            handleRedo();
            break;
          case 'c':
            e.preventDefault();
            handleCopy();
            break;
          case 'v':
            e.preventDefault();
            handlePaste();
            break;
          case 'a':
            e.preventDefault();
            handleSelectAll();
            break;
        }
      }

      if (e.key === 'Delete' || e.key === 'Backspace') {
        // Check if we're not in an input
        if (tag !== 'INPUT' && tag !== 'TEXTAREA' && tag !== 'SELECT') {
          e.preventDefault();
          handleDelete();
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [handleDelete, handleCopy, handlePaste, handleSelectAll, handleUndo, handleRedo]);
}

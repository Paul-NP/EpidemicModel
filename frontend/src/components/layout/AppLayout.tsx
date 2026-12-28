import { useEffect } from 'react';
import { TopMenuBar } from '../menu/TopMenuBar';
import { LeftPanel } from '../panels/LeftPanel';
import { RightPanel } from '../panels/RightPanel';
import { FlowCanvas } from '../canvas/FlowCanvas';
import { useUIStore } from '@/store/ui-store';
import { useKeyboardShortcuts } from '@/hooks/useKeyboardShortcuts';

export function AppLayout() {
  const rightPanelOpen = useUIStore((s) => s.rightPanelOpen);
  const setRightPanelOpen = useUIStore((s) => s.setRightPanelOpen);

  // Подключаем горячие клавиши
  useKeyboardShortcuts();

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden bg-gray-50">
      <TopMenuBar />
      <div className="flex-1 flex overflow-hidden">
        <LeftPanel />
        <FlowCanvas />
        {rightPanelOpen && <RightPanel />}
      </div>
    </div>
  );
}

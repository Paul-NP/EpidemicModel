interface CanvasToolbarProps {
  onAddStage: () => void;
  onAddFlow: () => void;
}

export function CanvasToolbar({ onAddStage, onAddFlow }: CanvasToolbarProps) {
  return (
    <div className="flex gap-2 bg-white rounded-lg shadow-md border border-gray-200 p-2">
      <button
        onClick={onAddStage}
        className="px-3 py-1.5 bg-blue-500 text-white text-sm rounded hover:bg-blue-600 transition-colors"
      >
        + Стадия
      </button>
      <button
        onClick={onAddFlow}
        className="px-3 py-1.5 bg-pink-500 text-white text-sm rounded hover:bg-pink-600 transition-colors"
      >
        + Поток
      </button>
    </div>
  );
}

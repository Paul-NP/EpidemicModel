import { useUIStore } from '@/store/ui-store';

export function TabBar() {
  const activeTab = useUIStore((s) => s.activeTab);
  const setActiveTab = useUIStore((s) => s.setActiveTab);

  return (
    <div className="flex items-center bg-gray-100 border-b border-gray-200 px-4">
      <button
        onClick={() => setActiveTab('constructor')}
        className={`px-4 py-2 text-sm font-medium rounded-t transition-colors ${
          activeTab === 'constructor'
            ? 'bg-white text-blue-600 border-t border-x border-gray-200'
            : 'text-gray-600 hover:text-gray-800'
        }`}
      >
        Конструктор
      </button>
      <button
        onClick={() => setActiveTab('results')}
        className={`px-4 py-2 text-sm font-medium rounded-t transition-colors ${
          activeTab === 'results'
            ? 'bg-white text-blue-600 border-t border-x border-gray-200'
            : 'text-gray-600 hover:text-gray-800'
        }`}
      >
        Результаты
      </button>
    </div>
  );
}

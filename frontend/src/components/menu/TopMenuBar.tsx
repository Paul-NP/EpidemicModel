import { useCallback, useRef } from 'react';
import { toast } from 'react-hot-toast';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@radix-ui/react-dropdown-menu';
import { useModelStore } from '@/store/model-store';
import { useFlowStore } from '@/store/flow-store';
import { useUIStore } from '@/store/ui-store';
import { useHistoryStore } from '@/store/history-store';
import { verifyModel, computeModel, getPng, getTex } from '@/services/api';
import { flowToModel, saveProject, loadProject } from '@/utils/serialization';
import { Model } from '@/types/model';
import type { ModelNode } from '@/types/flow';

export function TopMenuBar() {
  const modelState = useModelStore((s) => s);
  const flowState = useFlowStore((s) => s);
  const uiState = useUIStore((s) => s);
  const historyState = useHistoryStore((s) => s);

  // ---- Файл ----
  const handleNewModel = useCallback(() => {
    if (flowState.nodes.length > 0 && !confirm('Создать новую модель? Несохранённые изменения будут потеряны.')) return;
    flowState.setNodes([]);
    flowState.setEdges([]);
    flowState.setSelectedNodeIds([]);
    modelState.resetModel();
    historyState.clear();
    uiState.setResultsData(null);
    uiState.setVerificationResult(null);
    uiState.setActiveTab('constructor');
    toast.success('Новая модель создана');
  }, [flowState, modelState, historyState, uiState]);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleOpen = useCallback(() => {
    fileInputRef.current?.click();
  }, []);

  const handleFileLoad = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        try {
          const project = loadProject(ev.target?.result as string);
          if (!project) {
            toast.error('Неверный формат файла');
            return;
          }
          // Restore full model (including factors)
          modelState.loadModel(project.model);
          // Restore nodes and edges
          flowState.setNodes(project.nodes);
          flowState.setEdges(project.edges);
          flowState.setSelectedNodeIds([]);
          uiState.setResultsData(null);
          uiState.setVerificationResult(null);
          uiState.setActiveTab('constructor');
          toast.success(`Проект "${project.model.name}" загружен`);
        } catch {
          toast.error('Ошибка загрузки файла');
        }
      };
      reader.readAsText(file);
      if (fileInputRef.current) fileInputRef.current.value = '';
    },
    [modelState, flowState, uiState]
  );

  const handleSave = useCallback(
    (asNew: boolean = false) => {
      const project = saveProject(
        flowState.nodes,
        flowState.edges,
        modelState.model.name,
        modelState.model.duration,
        modelState.model.description || '',
        modelState.model.timeUnit,
        modelState.model.factors
      );
      const json = JSON.stringify(project, null, 2);
      const blob = new Blob([json], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = asNew ? `${project.model.name || 'model'}.json` : `${project.model.name || 'model'}.json`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success(asNew ? 'Проект сохранён как...' : 'Проект сохранён');
    },
    [flowState, modelState]
  );

  // ---- Правка ----
  const handleUndo = useCallback(() => {
    if (!historyState.canUndo) return;
    historyState.undo();
    historyState.restoreFromPresent();
    modelState.markDirty();
    toast.success('Отменено');
  }, [historyState, modelState]);

  const handleRedo = useCallback(() => {
    if (!historyState.canRedo) return;
    historyState.redo();
    historyState.restoreFromPresent();
    modelState.markDirty();
    toast.success('Повторено');
  }, [historyState, modelState]);

  const handleCopy = useCallback(() => {
    const copied = flowState.copyNodes();
    if (copied.length === 0) {
      toast.error('Ничего не выделено');
      return;
    }
    toast.success(`Скопировано ${copied.length} узл.`);
  }, [flowState]);

  const handlePaste = useCallback(() => {
    flowState.pasteNodes();
    modelState.markDirty();
    toast.success('Вставлено');
  }, [flowState, modelState]);

  const handleDelete = useCallback(() => {
    if (flowState.selectedNodeIds.length > 0) {
      flowState.removeNodes(flowState.selectedNodeIds);
      modelState.markDirty();
      toast.success(`Удалено ${flowState.selectedNodeIds.length} узл.`);
    }
  }, [flowState, modelState]);

  const handleSelectAll = useCallback(() => {
    const allIds = flowState.nodes.map((n) => n.id);
    flowState.setSelectedNodeIds(allIds);
  }, [flowState]);

  // ---- Модель ----
  const handleRunModel = useCallback(async () => {
    try {
      const modelData = flowToModel(flowState.nodes as ModelNode[], flowState.edges, modelState.model.factors);
      const fullModel: Model = {
        ...modelData,
        name: modelState.model.name,
        duration: modelState.model.duration,
        timeUnit: modelState.model.timeUnit,
      };
      // Сначала запускаем верификацию
      const verifyResult = await verifyModel(fullModel);
      if (!verifyResult.passed) {
        uiState.setVerificationResult(verifyResult);
        toast.error(`Верификация не пройдена: ${verifyResult.errors.length} ошибок`);
        return;
      }
      // Если верификация прошла — запускаем модель
      const csvData = await computeModel(fullModel);
      uiState.setResultsData(csvData);
      uiState.setVerificationResult({ passed: true, errors: [] });
      modelState.markClean();
      uiState.setActiveTab('results');
      toast.success('Модель запущена');
    } catch {
      toast.error('Ошибка запуска модели');
    }
  }, [flowState, modelState, uiState]);

  const handleVerify = useCallback(async () => {
    try {
      const modelData = flowToModel(flowState.nodes as ModelNode[], flowState.edges, modelState.model.factors);
      const fullModel: Model = {
        ...modelData,
        name: modelState.model.name,
        duration: modelState.model.duration,
        timeUnit: modelState.model.timeUnit,
      };
      const result = await verifyModel(fullModel);
      uiState.setVerificationResult(result);
      if (result.passed) {
        toast.success('Верификация пройдена');
      } else {
        toast.error(`Найдено ошибок: ${result.errors.length}`);
      }
    } catch {
      toast.error('Ошибка верификации');
    }
  }, [flowState, modelState, uiState]);

  const handleSaveCSV = useCallback(() => {
    const csvData = uiState.resultsData;
    if (!csvData) {
      toast.error('Нет результатов для сохранения');
      return;
    }
    const blob = new Blob([csvData], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${modelState.model.name || 'results'}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    toast.success('CSV сохранён');
  }, [uiState, modelState]);

  const handleSavePng = useCallback(async () => {
    try {
      const modelData = flowToModel(flowState.nodes as ModelNode[], flowState.edges, modelState.model.factors);
      const fullModel: Model = {
        ...modelData,
        name: modelState.model.name,
        duration: modelState.model.duration,
        timeUnit: modelState.model.timeUnit,
      };
      const blob = await getPng(fullModel);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${fullModel.name || 'charts'}.png`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success('PNG сохранён');
    } catch {
      toast.error('Ошибка сохранения PNG');
    }
  }, [flowState, modelState]);

  const handleExportTex = useCallback(async () => {
    try {
      const modelData = flowToModel(flowState.nodes as ModelNode[], flowState.edges, modelState.model.factors);
      const fullModel: Model = {
        ...modelData,
        name: modelState.model.name,
        duration: modelState.model.duration,
        timeUnit: modelState.model.timeUnit,
      };
      const tex = await getTex(fullModel);
      const blob = new Blob([tex], { type: 'text/plain' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${fullModel.name || 'equation'}.tex`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success('LaTeX экспортирован');
    } catch {
      toast.error('Ошибка экспорта LaTeX');
    }
  }, [flowState, modelState]);

  // ---- Справка ----
  const handleAbout = useCallback(() => {
    alert(
      'Редактор узловых моделей заболеваний\nВерсия 0.1.0\n\nВизуальный редактор для конструирования математических моделей развития заболеваний.'
    );
  }, []);

  const handleDocs = useCallback(() => {
    alert(
      'Инструкция:\n\n' +
      '1. Используйте кнопки "+ Стадия" и "+ Поток" для добавления узлов.\n' +
      '2. Соединяйте узлы перетаскиванием от портов.\n' +
      '3. Настройте параметры в левой панели.\n' +
      '4. Запустите модель для получения результатов.'
    );
  }, []);

  const handleShortcuts = useCallback(() => {
    alert(
      'Горячие клавиши:\n\n' +
      'Ctrl+Z — Отменить\n' +
      'Ctrl+Y — Повторить\n' +
      'Ctrl+C — Копировать\n' +
      'Ctrl+V — Вставить\n' +
      'Delete — Удалить\n' +
      'Ctrl+A — Выделить все'
    );
  }, []);

  // ---- Toggle right panel ----
  const handleToggleRightPanel = useCallback(() => {
    uiState.setRightPanelOpen(!uiState.rightPanelOpen);
  }, [uiState]);

  return (
    <div className="flex items-center bg-white border-b border-gray-200 px-2 py-1 text-sm select-none">
      {/* Скрытый input для загрузки файла */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".json"
        className="hidden"
        onChange={handleFileLoad}
      />

      {/* Файл */}
      <DropdownMenu>
        <DropdownMenuTrigger className="px-3 py-1 hover:bg-gray-100 rounded">
          Файл
        </DropdownMenuTrigger>
        <DropdownMenuContent className="bg-white border border-gray-200 rounded shadow-lg min-w-[160px]">
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleNewModel}>
            Новая модель
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleOpen}>
            Открыть...
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={() => handleSave(false)}>
            Сохранить
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={() => handleSave(true)}>
            Сохранить как...
          </DropdownMenuItem>
          <DropdownMenuSeparator className="border-t my-1" />
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={() => window.close()}>
            Выход
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>

      {/* Правка */}
      <DropdownMenu>
        <DropdownMenuTrigger className="px-3 py-1 hover:bg-gray-100 rounded">
          Правка
        </DropdownMenuTrigger>
        <DropdownMenuContent className="bg-white border border-gray-200 rounded shadow-lg min-w-[200px]">
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleUndo}>
            Отменить <span className="text-gray-400 ml-8">Ctrl+Z</span>
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleRedo}>
            Повторить <span className="text-gray-400 ml-8">Ctrl+Y</span>
          </DropdownMenuItem>
          <DropdownMenuSeparator className="border-t my-1" />
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleCopy}>
            Копировать <span className="text-gray-400 ml-8">Ctrl+C</span>
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handlePaste}>
            Вставить <span className="text-gray-400 ml-8">Ctrl+V</span>
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleDelete}>
            Удалить <span className="text-gray-400 ml-8">Delete</span>
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleSelectAll}>
            Выделить все <span className="text-gray-400 ml-8">Ctrl+A</span>
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>

      {/* Модель */}
      <DropdownMenu>
        <DropdownMenuTrigger className="px-3 py-1 hover:bg-gray-100 rounded">
          Модель
        </DropdownMenuTrigger>
        <DropdownMenuContent className="bg-white border border-gray-200 rounded shadow-lg min-w-[240px]">
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleRunModel}>
            Запустить модель
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleVerify}>
            Запустить верификацию
          </DropdownMenuItem>
          <DropdownMenuSeparator className="border-t my-1" />
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleSaveCSV}>
            Сохранить таблицу результатов (CSV)
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleSavePng}>
            Сохранить графики (PNG)
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleExportTex}>
            Export LaTeX
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>

      {/* Справка */}
      <DropdownMenu>
        <DropdownMenuTrigger className="px-3 py-1 hover:bg-gray-100 rounded">
          Справка
        </DropdownMenuTrigger>
        <DropdownMenuContent className="bg-white border border-gray-200 rounded shadow-lg min-w-[160px]">
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleAbout}>
            О программе
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleDocs}>
            Инструкция
          </DropdownMenuItem>
          <DropdownMenuItem className="px-4 py-2 hover:bg-gray-100 cursor-pointer" onClick={handleShortcuts}>
            Горячие клавиши
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>

      {/* Переключатель правой панели */}
      <button
        onClick={handleToggleRightPanel}
        className="ml-auto px-3 py-1 hover:bg-gray-100 rounded text-xs text-gray-500"
        title="Показать/скрыть правую панель"
      >
        {uiState.rightPanelOpen ? 'Скрыть панель ⟵' : 'Показать панель ⟶'}
      </button>
    </div>
  );
}

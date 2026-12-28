import { useMemo } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';

interface ResultsChartProps {
  csvData: string | null;
  timeUnit?: string;
}

export function ResultsChart({ csvData, timeUnit }: ResultsChartProps) {
  const chartData = useMemo(() => {
    if (!csvData) return [];

    const lines = csvData.trim().split('\n');
    if (lines.length < 2) return [];

    const headers = lines[0].split(',');
    const stageNames = headers.slice(1);

    const data = lines.slice(1).map((line) => {
      const values = line.split(',');
      const point: Record<string, string | number> = { step: parseInt(values[0]) };
      stageNames.forEach((name, i) => {
        point[name] = parseFloat(values[i + 1]) || 0;
      });
      return point;
    });

    return data;
  }, [csvData]);

  if (!csvData || chartData.length === 0) {
    return (
      <div className="flex items-center justify-center h-full text-gray-400 text-sm">
        Нет данных для отображения. Запустите модель для просмотра результатов.
      </div>
    );
  }

  // Генерация цветов для линий
  const colors = ['#3b82f6', '#ec4899', '#22c55e', '#f59e0b', '#8b5cf6', '#ef4444', '#06b6d4'];

  return (
    <div className="p-4 h-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
          <XAxis
            dataKey="step"
            label={{ value: timeUnit || 'Шаг', position: 'insideBottom', offset: -5 }}
          />
          <YAxis
            label={{ value: 'Численность', angle: -90, position: 'insideLeft' }}
          />
          <Tooltip />
          <Legend />
          {chartData.length > 0 &&
            Object.keys(chartData[0])
              .filter((key) => key !== 'step')
              .map((key, idx) => (
                <Line
                  key={key}
                  type="monotone"
                  dataKey={key}
                  stroke={colors[idx % colors.length]}
                  strokeWidth={2}
                  dot={false}
                  name={key}
                />
              ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

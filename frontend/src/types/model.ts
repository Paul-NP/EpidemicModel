// Типы домашней модели, соответствующие json_example.json

export interface Stage {
  name: string;
  num: number;
}

export interface Factor {
  name: string;
  value: number;
  latex: string;
}

export interface FlowEnd {
  [stageName: string]: string;  // stageName -> имя коэффициента
}

export interface FlowInducing {
  [stageName: string]: string;  // stageName -> имя коэффициента
}

export interface Flow {
  start: string;       // имя стадии
  factor: string;      // имя фактора или числовое значение
  end: FlowEnd;
  inducing: FlowInducing;
}

export interface Model {
  name: string;
  description?: string;
  stages: Stage[];
  factors: Factor[];
  flows: Flow[];
  duration: number;
  timeUnit?: string;
}

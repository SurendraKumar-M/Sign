let activeOwner: symbol | null = null;
const listeners = new Set<() => void>();

function notifyListeners(): void {
  listeners.forEach((listener) => listener());
}

export function subscribeToCameraSession(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function getActiveCameraSession(): symbol | null {
  return activeOwner;
}

export function acquireCameraSession(owner: symbol): boolean {
  if (activeOwner !== null && activeOwner !== owner) {
    return false;
  }

  if (activeOwner === owner) {
    return true;
  }

  activeOwner = owner;
  notifyListeners();
  return true;
}

export function releaseCameraSession(owner: symbol): void {
  if (activeOwner === owner) {
    activeOwner = null;
    notifyListeners();
  }
}

import { Menu } from '@base-ui/react/menu';
import { Model } from '@expressive/mvc';
import { Check, Monitor, Moon, Sun, SunMoon } from 'lucide-react';
import { Action } from './action';
import { PALETTES, THEME_KEY } from './tokens';

const options = [
  { value: 'system', label: 'System', Icon: Monitor },
  { value: 'light', label: 'Light', Icon: Sun },
  { value: 'dark', label: 'Dark', Icon: Moon },
] as const;

type Preference = (typeof options)[number]['value'];

function preference(value: string | null | undefined): Preference {
  return value === 'light' || value === 'dark' ? value : 'system';
}

/** Page, graph and canvas colors share a preference independent of the game. */
export class Theme extends Model {
  // The head has already read the saved preference before first paint.
  choice = preference(document.documentElement.dataset.theme);
  private readonly _media = matchMedia('(prefers-color-scheme: dark)');
  private systemDark = this._media.matches;

  get scheme() {
    if (this.choice === 'system') return this.systemDark ? 'dark' : 'light';
    return this.choice;
  }

  get palette() {
    return PALETTES[this.scheme];
  }

  choose(value: Preference) {
    this.choice = value;

    try {
      if (value === 'system') localStorage.removeItem(THEME_KEY);
      else localStorage.setItem(THEME_KEY, value);
    } catch {
      // The in-memory choice still works in a storage-restricted tab.
    }
  }

  protected new() {
    this.get(() => {
      const follow = () => (this.systemDark = this._media.matches);
      const sync = (event: StorageEvent) => {
        if (event.key !== THEME_KEY && event.key !== null) return;
        if (event.storageArea === window.localStorage) this.choice = preference(event.newValue);
      };

      this._media.addEventListener('change', follow);
      window.addEventListener('storage', sync);
      return () => {
        this._media.removeEventListener('change', follow);
        window.removeEventListener('storage', sync);
      };
    });

    this.get(({ scheme, palette }) => {
      const root = document.documentElement;
      root.dataset.theme = scheme;
      for (const [name, color] of Object.entries(palette))
        root.style.setProperty('--' + name, color);
    });
  }
}

export function ThemeMenu() {
  const { choice, choose } = Theme.get();
  const Icon = choice === 'system' ? SunMoon : choice === 'dark' ? Moon : Sun;

  return (
    <Menu.Root modal={false}>
      <Menu.Trigger className="theme-switch" aria-label="Theme" render={<Action />}>
        <Icon aria-hidden="true" />
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Positioner className="popover" align="end" sideOffset={6} collisionPadding={8}>
          <Menu.Popup className="theme-menu" aria-label="Theme">
            <Menu.RadioGroup value={choice} onValueChange={choose}>
              {options.map(({ value, label, Icon }) => (
                <Menu.RadioItem key={value} value={value} closeOnClick>
                  <Icon aria-hidden="true" />
                  {label}
                  <Menu.RadioItemIndicator>
                    <Check aria-hidden="true" />
                  </Menu.RadioItemIndicator>
                </Menu.RadioItem>
              ))}
            </Menu.RadioGroup>
          </Menu.Popup>
        </Menu.Positioner>
      </Menu.Portal>
    </Menu.Root>
  );
}

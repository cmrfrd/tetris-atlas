import { Popover } from '@base-ui/react/popover';
import { Component, get } from '@expressive/mvc';
import { Search } from 'lucide-react';
import type { FormEvent } from 'react';
import { stateFromId } from '../engine/state-id';
import { Action } from './action';
import { Explorer } from './explorer';

/** Resolve the entire position before changing the inspected board or bag. */
export class StateSearch extends Component {
  explorer = get(Explorer);
  open = false;
  pending = false;
  error = '';
  private _request?: AbortController;

  protected new() {
    this.get(() => () => this._request?.abort());
  }

  private reset() {
    this._request?.abort();
    this.pending = false;
    this.error = '';
  }

  private async submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const { archive, inspected, scene, inspect, display } = this.explorer;
    if (!archive || this.pending) return;
    const state = stateFromId(String(new FormData(event.currentTarget).get('id')));
    if (!state) {
      this.error = 'Enter a valid State ID, such as 3Z.';
      return;
    }
    this._request = new AbortController();
    const { signal } = this._request;
    this.pending = true;
    try {
      const node = await archive.find(state, signal);
      if (signal.aborted) return;
      if (!node) {
        this.error = 'No indexed position has this State ID.';
        return;
      }
      this.open = false;
      if ((inspected ?? scene)?.current.id !== node.id) {
        const address = { group: node.group, index: node.index };
        inspect(address);
        display(address, node);
      }
    } catch {
      if (!signal.aborted) this.error = 'Couldn’t read this part of the graph.';
    } finally {
      if (!signal.aborted) this.pending = false;
    }
  }

  render() {
    const { open, pending, error, submit, reset } = this;
    return (
      <Popover.Root
        open={open}
        onOpenChange={(value) => {
          reset();
          this.open = value;
        }}
      >
        <Popover.Trigger
          aria-label="Find by State ID"
          className="find-state"
          render={<Action />}
          onFocus={(event) => {
            // The popup unmounts before focus returns. Reopening the hint
            // here would make it consume the next Escape.
            if (!event.relatedTarget) event.preventBaseUIHandler();
          }}
        >
          <Search />
          <span>Find by State ID</span>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Positioner
            className="popover"
            side="top"
            align="start"
            collisionAvoidance={{ align: 'shift' }}
            sideOffset={7}
            collisionPadding={8}
          >
            <Popover.Popup className="state-search">
              <Popover.Title>Find by State ID</Popover.Title>
              <Popover.Description>Search all bags. IDs are case-insensitive.</Popover.Description>
              <form onSubmit={submit}>
                <input
                  aria-label="State ID"
                  name="id"
                  placeholder="Enter State ID"
                  autoCapitalize="characters"
                  autoCorrect="off"
                  spellCheck={false}
                  enterKeyHint="search"
                  aria-invalid={!!error}
                  aria-describedby={error ? 'state-search-error' : undefined}
                  autoComplete="off"
                  required
                  onChange={reset}
                />
                <Action hint="Open this position" disabled={pending}>
                  {pending ? 'Finding…' : 'Find'}
                </Action>
              </form>
              {error && (
                <p id="state-search-error" role="status">
                  {error}
                </p>
              )}
            </Popover.Popup>
          </Popover.Positioner>
        </Popover.Portal>
      </Popover.Root>
    );
  }
}

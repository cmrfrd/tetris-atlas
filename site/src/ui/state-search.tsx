import { Popover } from '@base-ui/react/popover';
import { Component, get } from '@expressive/mvc';
import { Search } from 'lucide-react';
import type { FormEvent } from 'react';
import { stateFromId } from '../engine/state-id';
import { Action } from './action';
import { Navigation } from './navigation';

/** Resolve the entire position before changing the inspected board or bag. */
export class StateSearch extends Component {
  navigation = get(Navigation);
  open = false;
  private invalid = false;

  private reset() {
    this.navigation.cancelSearch();
    this.invalid = false;
  }

  private async submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (this.navigation.pending === 'search') return;
    const state = stateFromId(String(new FormData(event.currentTarget).get('id')));
    if (!state) {
      this.invalid = true;
      return;
    }
    if (await this.navigation.search(state)) this.open = false;
  }

  protected new() {
    return () => this.navigation.cancelSearch();
  }

  render() {
    const {
      open,
      invalid,
      submit,
      reset,
      navigation: { pending, failure },
    } = this;
    const searching = pending === 'search';
    const error = invalid
      ? 'Enter a valid State ID, such as 3Z.'
      : failure?.lookup.kind === 'search' && failure.message;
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
                <Action hint="Open this position" disabled={searching}>
                  {searching ? 'Finding…' : 'Find'}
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

#!/bin/bash
git add -f output/.gitkeep
git reset _commit_msg.txt _do_commit.sh
git -c user.name="heaviland" -c user.email="heaviland@users.noreply.github.com" commit -F _commit_msg.txt

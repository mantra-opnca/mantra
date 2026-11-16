#!/bin/sh
# Starts munge, the Slurm controller and node daemon, and sshd in the foreground. The run's
# public key arrives in /keys/authorized_keys.
set -e
cp /keys/authorized_keys /home/mantra/.ssh/authorized_keys
chown mantra:mantra /home/mantra/.ssh/authorized_keys
chmod 600 /home/mantra/.ssh/authorized_keys
mkdir -p /run/munge && chown munge:munge /run/munge
su -s /bin/sh munge -c "/usr/sbin/munged --force"
/usr/sbin/slurmctld
/usr/sbin/slurmd
exec /usr/sbin/sshd -D -e
